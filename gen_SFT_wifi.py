"""
gen_SFT.py  (WiFi / WLAN 版)
=================
RF-GPT 复现 —— 第二步：把每个 WLAN 配置（元数据）合成成「多指令」SFT 数据集。
对应论文 Sec.III-B「Spectrogram Instruction Synthesis」与 Fig.4。

★ 本受控版本只保留「5 个任务」，其余任务（调制识别、开放式描述、信号上下文等）全部删除 ★
  数据集只让三个标签变化（num_users / num_packets / packet_duration，见 generate_wifi_dataset.m），
  因此这里只为下面 5 个任务构建提示词：
      wlan_technology    : 协议/技术识别 (WTR)                 -> "WLAN"
      num_users          : 用户数 (WNUC)                       -> 整数 {1,2,4}
      num_packets        : 捕获窗内 PPDU 数                      -> 整数 {1,2,3}
      packet_duration    : 每包数据段时长                        -> "short" / "long"
      ofdma_mode         : 是否多用户 OFDMA（特定任务，是/否）   -> num_users>=2 ? yes : no

★ 设计要点（faithful to paper + 一个加固）★
  论文流程（Fig.4）：caption -> 采样任务模板 -> 把部分字段当隐藏上下文喂给 text-only LLM ->
  生成多样化 QA -> 解析校验入库。
  我们的加固：合成数据有「完美 ground truth」。对所有任务，答案标签由元数据**确定性给出**，
  LLM 只负责「把问法说得多样、把答案写自然」；随后用 ground truth **校验** LLM 答案，
  标签缺失/不符就**回退**成规范答案，绝不把错标签写进训练集。

★ 自包含 ★
  不依赖任何 captioner；MATLAB 单用户时 users 可能被编码成 dict，这里内置 _normalize_users 规整成 list。

数据流：
  dataset_wifi/meta/*.json  --(本脚本 + LLM)-->  dataset_wifi/instructions.jsonl
  （每行一条 SFT 样本：image / instruction / answer / task_type / ... ）

依赖：pip install openai
鉴权：把 key 放环境变量 DEEPSEEK_API_KEY（推荐），或在底部 CONFIG 的 api_key_file 指向一个只含
      key 的文件。请勿把 key 硬编码进本文件再提交到 git。
离线先跑通：把 CONFIG 里 dry_run 设 True，不调用 API，用确定性模板出数据，验证整条链路。
断点续跑：输出 JSONL 增量追加；重跑自动跳过已完成的 (waveform_id, task_type)。
"""

import os
import re
import json
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


# --------------------------------------------------------------------------- #
# 0. 生成器系统提示                                                            #
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are an RF (radio-frequency) domain expert who authors training data for a "
    "vision-language model that reads RF spectrograms of WLAN (Wi-Fi) signals. You are given "
    "GROUND-TRUTH facts about a single spectrogram, produced by a standards-compliant WLAN "
    "(802.11ax) waveform simulator, so the facts are exact and trustworthy. Write diverse, "
    "natural-sounding instruction-answer pairs that an RF engineer might ask about this "
    "spectrogram. Vary the wording, tone and sentence structure across pairs. Every answer must "
    "be fully consistent with the given ground truth and must never invent facts that were not "
    "provided. Always reply with valid json."
)


# --------------------------------------------------------------------------- #
# 1. 元数据规整 + 场景事实                                                     #
# --------------------------------------------------------------------------- #
def _normalize_users(m):
    """MATLAB 单元素 struct 会被 jsonencode 成 dict；规整成 list（幂等）。"""
    u = m.get("users")
    if isinstance(u, dict):
        m["users"] = [u]
    elif u is None:
        m["users"] = []
    return m


def scene_facts(m):
    tech = "WLAN"  # 协议恒为 WLAN（Wi-Fi）
    return {
        "tech": tech,
        "standard": m.get("standard", "802.11ax"),
        "link": "downlink" if m.get("link_direction") == "DL" else "uplink",
        "bw": m.get("channel_bandwidth_mhz"),
        "mcs": m.get("mcs"),
        "num_users": int(m.get("num_users", 1)),
        "num_packets": int(m.get("num_packets", 1)),
        "duration_class": m.get("packet_duration_class", "short"),
        "ofdma": bool(m.get("ofdma_multiuser", int(m.get("num_users", 1)) >= 2)),
        "phy_format": m.get("phy_format", ""),
    }


def _oneliner(f):
    ofdma = "multi-user OFDMA" if f["ofdma"] else "single-user (no OFDMA)"
    return (f"{f['tech']} ({f['standard']}) {f['link']}; channel bandwidth {f['bw']} MHz; "
            f"{f['num_users']} user(s); {f['num_packets']} packet(s) in the capture window; "
            f"each packet has a {f['duration_class']} time duration; transmission is {ofdma}.")


# --------------------------------------------------------------------------- #
# 2. 任务库：按场景生成「适用任务」列表（只含受控版的 5 个任务）                #
#    每个任务带：ground truth、规范答案(canon_a)、模板问题、校验方式            #
# --------------------------------------------------------------------------- #
def build_tasks(f):
    one = _oneliner(f)
    tasks = []

    # (1) WTR：协议/技术识别
    tasks.append(dict(
        task_type="wlan_technology", difficulty="easy", kind="closed", answer_kind="anyof",
        context=one, gt=["WLAN", "Wi-Fi", "WiFi", "802.11"],
        desc="Identify the wireless communication technology/standard shown in the spectrogram.",
        canon_q="Which wireless technology produced this signal?",
        canon_a="This signal is WLAN (Wi-Fi, 802.11ax).",
    ))

    # (2) WNUC：用户数
    tasks.append(dict(
        task_type="num_users", difficulty="medium", kind="closed", answer_kind="int",
        context=one, gt=int(f["num_users"]),
        desc="Count how many distinct user (STA) transmissions are present.",
        canon_q="How many distinct users (STAs) are present?",
        canon_a=f"There are {f['num_users']} user(s) present.",
    ))

    # (3) 包数（时间方向突发数）
    tasks.append(dict(
        task_type="num_packets", difficulty="medium", kind="closed", answer_kind="int",
        context=one, gt=int(f["num_packets"]),
        desc="Count how many separate packets (PPDU bursts) appear along the time axis.",
        canon_q="How many packets (bursts) are present in this capture?",
        canon_a=f"There are {f['num_packets']} packet(s) in the capture.",
    ))

    # (4) 包时长（时间方向宽度）
    dur = f["duration_class"]
    tasks.append(dict(
        task_type="packet_duration", difficulty="easy", kind="closed", answer_kind="str",
        context=one, gt=dur,
        desc="Classify the time duration of each packet as either 'short' or 'long'.",
        canon_q="Is each packet short or long in time duration?",
        canon_a=f"Each packet has a {dur} time duration.",
    ))

    # (5) 特定任务：是否多用户 OFDMA（是/否）
    if f["ofdma"]:
        gt_phr = ["multi-user", "multiuser", "ofdma", "yes"]
        canon_a = "Yes, this is a multi-user OFDMA transmission (the band is split into per-user RUs)."
    else:
        gt_phr = ["single-user", "single user", "not ofdma", "no ofdma", "not a multi", "not multi"]
        canon_a = "No, this is a single-user transmission; it does not use OFDMA."
    tasks.append(dict(
        task_type="ofdma_mode", difficulty="medium", kind="closed", answer_kind="ofdma",
        is_multi=bool(f["ofdma"]),
        context=one, gt=gt_phr,
        desc=("Decide whether this is a multi-user OFDMA transmission (the channel is divided into "
              "per-user resource units, RUs) or a single-user transmission. Answer clearly with "
              "either 'multi-user OFDMA' or 'single-user'."),
        canon_q="Is this a multi-user OFDMA transmission or a single-user transmission?",
        canon_a=canon_a,
    ))

    # 加 bookkeeping：template_id
    for t in tasks:
        t["template_id"] = f"{t['task_type']}_v1"
    return tasks


# --------------------------------------------------------------------------- #
# 3. 校验：LLM 答案是否含 ground-truth 标签                                     #
# --------------------------------------------------------------------------- #
def _ints_in(text):
    return set(int(x) for x in re.findall(r"-?\d+", text))


def _ofdma_ok(answer, is_multi):
    """是否多用户 OFDMA 的专用判定（避免被 'downlink' 等含 'no' 的词误判）：
       多用户为真：要说到 OFDMA/multi-user，且不出现 'single'，也不是被否定的 'no/not ofdma'。
       单用户为真：要么说 'single'，要么对 OFDMA 做了否定（does not use ofdma / no ofdma / without ...）。"""
    a = (answer or "").lower()
    says_single = "single" in a
    says_ofdma  = ("ofdma" in a) or ("multi-user" in a) or ("multiuser" in a)
    negated = any(p in a for p in [
        "no ofdma", "not ofdma", "not use ofdma", "does not use ofdma", "doesn't use ofdma",
        "without ofdma", "no, ", "not a multi", "not multi", "isn't ofdma", "is not ofdma",
    ])
    if is_multi:
        return says_ofdma and (not says_single) and (not negated)
    return says_single or negated


def answer_ok(answer, task):
    if not answer or not answer.strip():
        return False
    kind, gt = task["answer_kind"], task["gt"]
    a = answer.lower()
    if kind == "int":
        return int(gt) in _ints_in(answer)
    if kind == "str":
        return str(gt).lower() in a
    if kind == "multi":            # 需全部命中
        return all(str(x).lower() in a for x in gt)
    if kind == "anyof":            # 命中任意一个即可（用于技术识别）
        return any(str(x).lower() in a for x in gt)
    if kind == "ofdma":            # 是否多用户 OFDMA 的专用判定
        return _ofdma_ok(answer, task.get("is_multi", True))
    return True


# --------------------------------------------------------------------------- #
# 4. LLM 调用（openai 兼容接口）                                               #
# --------------------------------------------------------------------------- #
def resolve_api_key(cfg):
    """按优先级取 key：1) CONFIG["api_key"]  2) CONFIG["api_key_file"]  3) 环境变量。
    顺带 strip()，去掉复制粘贴常带的空格/换行（401 的常见隐形原因）。"""
    key = (cfg.get("api_key") or "").strip()
    if key:
        return key
    kf = (cfg.get("api_key_file") or "").strip()
    if kf and os.path.exists(kf):
        with open(kf, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
        if key:
            return key
    return (os.environ.get(cfg.get("api_key_env", "DEEPSEEK_API_KEY"), "") or "").strip()


def get_client(cfg, api_key):
    from openai import OpenAI   # 延迟导入：dry_run 下无需装 openai
    return OpenAI(api_key=api_key, base_url=cfg["base_url"])


def _user_prompt(task, k):
    if task["answer_kind"] == "multi":
        gt_str = ", ".join(f'"{x}"' for x in task["gt"])
        must = f"the answer MUST explicitly contain all of these tokens: {gt_str}."
    elif task["answer_kind"] in ("anyof", "ofdma"):
        gt_str = ", ".join(f'"{x}"' for x in task["gt"])
        must = f"the answer MUST explicitly contain at least one of these tokens: {gt_str}."
    else:
        must = f'the answer MUST explicitly contain the exact value "{task["gt"]}".'
    return (
        "Spectrogram facts (GROUND TRUTH from a WLAN simulator):\n"
        f"{task['context']}\n\n"
        f"Task: {task['desc']}\n"
        f"Generate {k} DIFFERENT instruction-answer pairs as json:\n"
        "- \"instruction\": a natural-language question to elicit this attribute. Vary the wording "
        "each time and do NOT reveal the answer inside the question.\n"
        f"- \"answer\": a concise, natural, correct reply; {must}\n\n"
        "Return json with exactly this shape:\n"
        "{\"pairs\": [{\"instruction\": \"...\", \"answer\": \"...\"}]}"
    )


def call_llm_pairs(client, cfg, task, k):
    """返回 [{'instruction':..,'answer':..}, ...]；失败抛异常（外层重试）。"""
    kwargs = dict(
        model=cfg["model"],
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": _user_prompt(task, k)}],
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        response_format={"type": "json_object"},
        stream=False,
    )
    think = cfg.get("thinking")        # "disabled"/"enabled"=显式发该参数；None/其它=不发（最标准）
    if think in ("enabled", "disabled"):
        kwargs["extra_body"] = {"thinking": {"type": think}}
    resp = client.chat.completions.create(**kwargs)
    content = (resp.choices[0].message.content or "").strip()
    if content.startswith("```"):   # 兜底：偶尔带 ```json 围栏
        content = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", content).strip()
    data = json.loads(content)
    pairs = data.get("pairs", [])
    return [p for p in pairs if isinstance(p, dict) and p.get("instruction") and p.get("answer")]


# --------------------------------------------------------------------------- #
# 5. 单个 (scene, task) 作业 -> 输出记录列表                                    #
# --------------------------------------------------------------------------- #
def process_task(client, cfg, wid, image, task):
    k = cfg["k_per_task"]
    pairs = []
    used_fallback = False
    if cfg["dry_run"]:
        # 离线模板：1 条模板问 + 规范答案（用于验证链路 / API 不可用时回退）
        pairs = [{"instruction": task["canon_q"], "answer": task["canon_a"]}]
        used_fallback = True
    else:
        last_err = None
        for attempt in range(cfg["max_retries"]):
            try:
                pairs = call_llm_pairs(client, cfg, task, k)
                if pairs:
                    break
            except Exception as e:  # noqa  (网络/JSON/空内容都在此重试)
                last_err = e
            time.sleep(cfg["backoff_base"] * (2 ** attempt) + random.random())
        if not pairs:
            # 多次失败：回退成规范模板，保证该任务至少有一条正确样本
            print(f"  [fallback] {wid}/{task['task_type']}: {last_err}")
            pairs = [{"instruction": task["canon_q"], "answer": task["canon_a"]}]
            used_fallback = True

    if cfg["dry_run"]:
        source = "template"
    elif used_fallback:
        source = "fallback"
    else:
        source = cfg["model"]

    # 校验 + 去重 + 组装
    recs, seen_q = [], set()
    for p in pairs:
        instr = p["instruction"].strip()
        ans = p["answer"].strip()
        if instr.lower() in seen_q:
            continue
        seen_q.add(instr.lower())
        validated = answer_ok(ans, task)
        if not validated:
            ans = task["canon_a"]   # 标签缺失 -> 用规范答案兜底（绝不输出错标签）
        recs.append({
            "waveform_id": wid,
            "image": image,
            "instruction": instr,
            "answer": ans,
            "task_type": task["task_type"],
            "difficulty": task["difficulty"],
            "template_id": task["template_id"],
            "source": source,
            "validated": bool(validated),
            "fallback": used_fallback,   # True=模板兜底（非真 LLM 生成）；续跑时会重试这些
        })
    return recs


# --------------------------------------------------------------------------- #
# 6. 主流程：枚举元数据 -> 建作业 -> 并发跑 -> 增量写 JSONL（可续跑）            #
# --------------------------------------------------------------------------- #
def load_done(out_path):
    """已完成的 (waveform_id, task_type) 集合，用于断点续跑。
    只把「非 fallback」的结果算作已完成 —— 上次因鉴权/网络失败写下的模板兜底行，续跑时会被
    重新用真 LLM 生成（而不是被当成已完成跳过）。"""
    done = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if r.get("fallback", False):
                        continue
                    done.add((r.get("waveform_id"), r.get("task_type")))
                except Exception:  # noqa
                    pass
    return done


def run(cfg):
    meta_dir = os.path.join(cfg["data_dir"], "meta")
    metas = sorted(f for f in os.listdir(meta_dir) if f.endswith(".json"))
    if cfg["limit_scenes"]:
        metas = metas[:cfg["limit_scenes"]]

    out_path = cfg["out"]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done = load_done(out_path)
    if done:
        print(f"续跑：已存在 {len(done)} 个 (scene,task) 结果，将跳过。")

    # 建作业列表
    jobs = []
    for fname in metas:
        with open(os.path.join(meta_dir, fname), "r", encoding="utf-8") as fh:
            m = json.load(fh)
        _normalize_users(m)
        f = scene_facts(m)
        wid = m.get("waveform_id", os.path.splitext(fname)[0])
        image = m.get("spectrogram_path", f"spec/{wid}.png")
        active = set(cfg["active_tasks"]) if cfg["active_tasks"] else None
        for task in build_tasks(f):
            if active is not None and task["task_type"] not in active:
                continue
            if (wid, task["task_type"]) in done:
                continue
            jobs.append((wid, image, task))

    print(f"待生成作业数: {len(jobs)}（场景 {len(metas)}，每作业产 ~{cfg['k_per_task']} 条）")
    if not jobs:
        print("没有新作业。")
        return

    if cfg["dry_run"]:
        client = None
    else:
        key = resolve_api_key(cfg)
        if not key:
            raise SystemExit(
                "未找到 API key。二选一：\n"
                f"  1) 设环境变量 {cfg.get('api_key_env','DEEPSEEK_API_KEY')}（在运行本脚本的同一进程里设）\n"
                "  2) 在底部 CONFIG 里设 \"api_key_file\": \"deepseek_key.txt\" 指向一个只含 key 的文件\n"
                "  （为安全起见，不建议把 key 直接硬编码进本文件。）")
        print(f"使用 API key: {key[:6]}...{key[-4:]}（长度 {len(key)}）")
        client = get_client(cfg, key)
        # 预检：先发 1 个最简请求确认鉴权 OK，避免成千上万个作业全部 fallback 空跑
        try:
            client.chat.completions.create(
                model=cfg["model"],
                messages=[{"role": "user", "content": "ping, reply with: ok"}],
                max_tokens=5, stream=False)
            print("预检通过：鉴权 OK，开始批量生成。\n")
        except Exception as e:  # noqa
            raise SystemExit(f"预检失败，已中止（避免空跑 {len(jobs)} 个作业）：{e}")

    lock = threading.Lock()
    n_pairs = [0]
    fout = open(out_path, "a", encoding="utf-8")

    def worker(job):
        wid, image, task = job
        return process_task(client, cfg, wid, image, task)

    try:
        with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as ex:
            futs = {ex.submit(worker, j): j for j in jobs}
            done_cnt = 0
            for fut in as_completed(futs):
                recs = fut.result()
                with lock:
                    for r in recs:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_pairs[0] += len(recs)
                done_cnt += 1
                if done_cnt % 20 == 0:
                    print(f"  作业 {done_cnt}/{len(jobs)}，累计样本 {n_pairs[0]}")
    finally:
        fout.close()

    print(f"完成。新增样本 {n_pairs[0]} 条 -> {out_path}")


# --------------------------------------------------------------------------- #
# 7. 入口（IDE 点 ▶ Run；参数都在这里改）                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CONFIG = {
        # —— 路径 ——（相对当前工作目录；cwd 不是仓库根就改绝对路径）
        "data_dir": "dataset_wifi",
        "out":      "dataset_wifi/instructions.jsonl",

        # —— LLM / openai 兼容接口 ——
        "base_url":    "https://api.deepseek.com",
        "model":       "deepseek-v4-flash",
        # —— 鉴权（优先级 api_key > api_key_file > 环境变量；不要把 key 硬编码并提交到 git）——
        "api_key":      "sk-b2e84d742ede4dc69df1c22e2388d4b3",                          # 留空：走 api_key_file 或环境变量
        "api_key_file": "",                          # 例如 "deepseek_key.txt"（只含一行 key）
        "api_key_env":  "DEEPSEEK_API_KEY",
        "temperature": 0.9,                          # 问法多样性；标签靠校验保证正确
        "max_tokens":  1024,
        "thinking":    None,                         # "disabled"/"enabled" 显式发该参数; None=不发（最标准）

        # —— 生成规模 ——
        "k_per_task":   3,        # 每个任务向 LLM 要几条不同问法
        # 只跑受控版的 5 个任务（也是 build_tasks 的全部产物）
        "active_tasks": ["wlan_technology", "num_users", "num_packets",
                         "packet_duration", "ofdma_mode"],
        "limit_scenes": None,     # 只处理前 N 个场景（先小样验证）；None=全部

        # —— 工程 ——
        "max_workers":  16,       # 并发请求数（遇限流就调小）
        "max_retries":  3,
        "backoff_base": 1.0,

        # —— 离线/调试 ——
        "dry_run": False,          # True=不调用 API，用确定性模板出数据，先把链路跑通；放量改 False
    }

    random.seed(0)
    run(CONFIG)
