"""
gen_SFT_lte.py
=================
RF-GPT 复现 —— 第二步（LTE 版）：把每个 LTE RF 配置（元数据）合成成「多指令」SFT 数据集。
与 gen_SFT.py（NR 版）逐处平行，只把任务集换成 LTE 受控版的 6 个任务。

★ 本受控版本只为「6 个任务」构建提示词（对应 generate_lte_dataset.m 只变三个标签）★
      wtr_technology    : 协议/技术识别 (WTR, 协议辨识)   -> "4G LTE"
      wtr_tech_link     : 技术 + 链路方向 (WTR)          -> "4G LTE" + "downlink"
      lte_num_ues       : UE 个数                        -> 整数 {1,2,3}
      lte_bandwidth     : 信道带宽 (MHz)                 -> {5, 10, 20}      ← 视觉特征：频谱宽度
      lte_duplex        : 双工方式                       -> {FDD, TDD}       ← 视觉特征：时域 gap
      overlap_analysis  : 时频重叠 (WBOD, 仅 num_ues>=2) -> neither/time-only/frequency-only

  为什么挑「带宽 + 双工」当那两个自定特征：它们是 LTE 谱图上最肉眼可分、最利于 VLM 学的两个维度
  （带宽=频谱占用宽度；双工=时域占用结构，TDD 的上行子帧在 DL 谱图里是规律空白）。调制阶数几乎
  不改谱图，故在生成器里已固定为 QPSK、不作为任务。

★ 设计要点（与 NR 版一致）★
  合成数据有「完美 ground truth」：所有任务答案标签由元数据**确定性算出**，LLM 只负责把问法说
  多样、答案写自然；随后用 ground truth **校验** LLM 答案，标签缺失/不符就**回退**成规范答案，
  绝不把错标签写进训练集。时频重叠优先直接读 meta['overlap_global_label']（= benchmark 标签）。

★ 自包含 ★
  不 import captioner。单 UE 时 MATLAB 把 signals 编码成 dict，这里内置 _normalize_signals 规整成 list。

数据流：
  dataset_lte/meta/*.json  --(本脚本 + LLM)-->  dataset_lte/instructions.jsonl

依赖：pip install openai
鉴权：把 key 放环境变量 DEEPSEEK_API_KEY（推荐），或在底部 CONFIG 的 api_key_file 指向只含 key 的文件。
      请勿把 key 硬编码进本文件再提交到 git。
离线先跑通：CONFIG 里 dry_run=True，不调 API，用确定性模板验证整条链路。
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
    "vision-language model that reads RF spectrograms. You are given GROUND-TRUTH facts "
    "about a single spectrogram, produced by a standards-compliant wireless simulator, so "
    "the facts are exact and trustworthy. Write diverse, natural-sounding instruction-answer "
    "pairs that an RF engineer might ask about this spectrogram. Vary the wording, tone and "
    "sentence structure across pairs. Every answer must be fully consistent with the given "
    "ground truth and must never invent facts that were not provided. Always reply with valid json."
)


# --------------------------------------------------------------------------- #
# 1. 元数据规整 + 确定性 ground truth                                          #
# --------------------------------------------------------------------------- #
def _normalize_signals(m):
    """MATLAB 单元素 struct 会被 jsonencode 成 dict；规整成 list（幂等）。"""
    sig = m.get("signals")
    if isinstance(sig, dict):
        m["signals"] = [sig]
    elif sig is None:
        m["signals"] = []
    return m


def _overlap_from_signals(signals):
    """论文 WBOD-Easy 全局重叠标签（Eq.33-34 聚合），基于 slot 与 PRB 区间。
    仅作为 meta 缺字段时的回退；正常路径直接读 meta['overlap_global_label']。"""
    n = len(signals)
    if n < 2:
        return "neither"
    has_t = has_f = has_both = False
    for i in range(n):
        for j in range(i + 1, n):
            a, b = signals[i], signals[j]
            t_ov = max(a["slot_start"], b["slot_start"]) < min(a["slot_end"] + 1, b["slot_end"] + 1)
            f_ov = max(a["prb_start"],  b["prb_start"])  < min(a["prb_end"]  + 1, b["prb_end"]  + 1)
            if t_ov and f_ov:
                has_both = True
            elif t_ov:
                has_t = True
            elif f_ov:
                has_f = True
    if has_both:
        return "both"
    if has_t and has_f:
        return "both"
    if has_t:
        return "time-only"
    if has_f:
        return "frequency-only"
    return "neither"


def scene_facts(m):
    sigs = m["signals"]
    tech = "4G LTE" if m.get("technology") == "LTE" else m.get("technology", "?")
    link = "downlink" if m.get("link_direction") == "DL" else "uplink"
    duplex = m.get("duplex_mode", "?")
    bw_raw = m.get("channel_bandwidth_mhz")
    try:
        bw = int(round(float(bw_raw)))     # 本数据集带宽为整数 MHz：5/10/20
    except (TypeError, ValueError):
        bw = bw_raw
    overlap = m.get("overlap_global_label")
    if overlap is None:
        overlap = _overlap_from_signals(sigs)
    return {
        "tech": tech,
        "link": link,
        "link_short": m.get("link_direction"),
        "duplex": duplex,
        "bw": bw,
        "scs": m.get("subcarrier_spacing_khz"),   # LTE 固定 15
        "num_ues": m.get("num_ues"),
        "signals": sigs,
        "overlap": overlap,
    }


def _oneliner(f):
    return (f"{f['tech']} {f['link']}; channel bandwidth {f['bw']} MHz; "
            f"{f['duplex']} duplex; subcarrier spacing {f['scs']} kHz; {f['num_ues']} UE(s).")


def _per_ue_extents(f):
    """重叠任务用：每个 UE 的频域(PRB) + 时域(slot/绝对时间) 占用。"""
    out = []
    for s in f["signals"]:
        out.append(
            f"UE{s['ue_index']}: PRBs {s['prb_start']}-{s['prb_end']}, "
            f"slots {s['slot_start']}-{s['slot_end']} "
            f"(time {s['time_start_ms']:.2f}-{s['time_end_ms']:.2f} ms)"
        )
    return "; ".join(out)


# --------------------------------------------------------------------------- #
# 2. 任务库：只含受控版的 6 个 LTE 任务                                         #
# --------------------------------------------------------------------------- #
def build_tasks(f):
    one = _oneliner(f)
    tasks = []

    # WTR：技术识别（协议辨识）
    tasks.append(dict(
        task_type="wtr_technology", difficulty="easy", kind="closed", answer_kind="str",
        context=one, gt="4G LTE",
        desc="Identify the wireless communication technology/standard shown in the spectrogram.",
        canon_q="Which wireless technology produced this signal?",
        canon_a="This signal is 4G LTE.",
    ))
    # # WTR：技术 + 链路方向（本数据集链路恒为 downlink）
    # tasks.append(dict(
    #     task_type="wtr_tech_link", difficulty="easy", kind="closed", answer_kind="multi",
    #     context=one, gt=["4G LTE", f["link"]],
    #     desc="Identify BOTH the technology and the link direction (downlink or uplink).",
    #     canon_q="What technology and link direction does this spectrogram show?",
    #     canon_a=f"This is 4G LTE, {f['link']}.",
    # ))
    # UE 数
    tasks.append(dict(
        task_type="lte_num_ues", difficulty="medium", kind="closed", answer_kind="int",
        context=one, gt=int(f["num_ues"]),
        desc="Count how many distinct UE (user) transmissions are present.",
        canon_q="How many distinct UEs are present?",
        canon_a=f"There are {f['num_ues']} UE(s) present.",
    ))
    # 信道带宽（视觉特征：频谱占用宽度；本数据集 ∈ {5,10,20} MHz）
    tasks.append(dict(
        task_type="lte_bandwidth", difficulty="easy", kind="closed", answer_kind="int",
        context=one, gt=int(f["bw"]),
        desc="Determine the channel bandwidth in MHz (one of 5, 10, or 20).",
        canon_q="What is the channel bandwidth in MHz?",
        canon_a=f"The channel bandwidth is {f['bw']} MHz.",
    ))
    # 双工方式（视觉特征：时域占用结构 FDD 连续 / TDD 有上行子帧空白）
    tasks.append(dict(
        task_type="lte_duplex", difficulty="medium", kind="closed", answer_kind="str",
        context=one, gt=f["duplex"],
        desc=("Identify the duplex mode: FDD (continuous downlink across all subframes) or "
              "TDD (periodic uplink subframes appear as empty gaps in the downlink)."),
        canon_q="What is the duplex mode, FDD or TDD?",
        canon_a=f"This signal uses {f['duplex']} duplexing.",
    ))

    # 时频重叠（WBOD-Easy，仅多 UE）
    if f["num_ues"] >= 2:
        lab = f["overlap"]
        # canon_a 必须含字面标签（与校验/benchmark 的 exact-match 口径一致）
        if lab == "neither":
            canon_a = "The signals do not overlap in time or frequency (neither)."
        elif lab == "time-only":
            canon_a = "The signals overlap in time but not in frequency (time-only)."
        elif lab == "frequency-only":
            canon_a = "The signals overlap in frequency but not in time (frequency-only)."
        else:  # 'both'（受控数据集中不会出现，仅作兜底）
            canon_a = "The signals overlap in both time and frequency (both)."
        tasks.append(dict(
            task_type="overlap_analysis", difficulty="hard", kind="closed", answer_kind="str",
            context=one + " Per-UE time/frequency extents: " + _per_ue_extents(f)
                        + f" Overall overlap relationship: {lab}.",
            gt=lab,
            desc=("Describe whether the signals overlap in time and/or frequency. "
                  "Answer with exactly one of: neither, time-only, frequency-only, both."),
            canon_q="Do any signals overlap in time and/or frequency? Answer with one of: "
                    "neither / time-only / frequency-only / both.",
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


def answer_ok(answer, task):
    if not answer or not answer.strip():
        return False
    kind, gt = task["answer_kind"], task["gt"]
    a = answer.lower()
    if kind == "int":
        return int(gt) in _ints_in(answer)
    if kind == "str":
        return str(gt).lower() in a
    if kind == "multi":
        return all(str(x).lower() in a for x in gt)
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
    else:
        must = f'the answer MUST explicitly contain the exact value "{task["gt"]}".'
    return (
        "Spectrogram facts (GROUND TRUTH from a wireless simulator):\n"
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
        pairs = [{"instruction": task["canon_q"], "answer": task["canon_a"]}]
        used_fallback = True
    else:
        last_err = None
        for attempt in range(cfg["max_retries"]):
            try:
                pairs = call_llm_pairs(client, cfg, task, k)
                if pairs:
                    break
            except Exception as e:  # noqa
                last_err = e
            time.sleep(cfg["backoff_base"] * (2 ** attempt) + random.random())
        if not pairs:
            print(f"  [fallback] {wid}/{task['task_type']}: {last_err}")
            pairs = [{"instruction": task["canon_q"], "answer": task["canon_a"]}]
            used_fallback = True

    if cfg["dry_run"]:
        source = "template"
    elif used_fallback:
        source = "fallback"
    else:
        source = cfg["model"]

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
            "fallback": used_fallback,
        })
    return recs


# --------------------------------------------------------------------------- #
# 6. 主流程：枚举元数据 -> 建作业 -> 并发跑 -> 增量写 JSONL（可续跑）            #
# --------------------------------------------------------------------------- #
def load_done(out_path):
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

    jobs = []
    for fname in metas:
        with open(os.path.join(meta_dir, fname), "r", encoding="utf-8") as fh:
            m = json.load(fh)
        _normalize_signals(m)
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
# 7. 入口（VSCode 点 ▶ Run；参数都在这里改）                                    #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CONFIG = {
        # —— 路径 ——（相对当前工作目录；cwd 不是仓库根就改绝对路径）
        "data_dir": "dataset_lte",
        "out":      "dataset_lte/instructions.jsonl",

        # —— LLM / openai 兼容接口 ——
        "base_url":    "https://api.deepseek.com",
        "model":       "deepseek-v4-flash",
        # —— 鉴权（优先级 api_key_file > 环境变量；不要把 key 硬编码并提交到 git）——
        "api_key":      "sk-b2e84d742ede4dc69df1c22e2388d4b3",                          # 留空：走 api_key_file 或环境变量
        "api_key_file": "",                          # 例如 "deepseek_key.txt"（只含一行 key）
        "api_key_env":  "DEEPSEEK_API_KEY",
        "temperature": 0.9,
        "max_tokens":  1024,
        "thinking":    "disabled",

        # —— 生成规模 ——
        "k_per_task":   3,
        # 只跑受控版的 6 个任务（也是 build_tasks 的全部产物）
        "active_tasks": ["wtr_technology", "lte_num_ues",
                         "lte_bandwidth", "lte_duplex", "overlap_analysis"],
        "limit_scenes": None,

        # —— 工程 ——
        "max_workers":  16,
        "max_retries":  3,
        "backoff_base": 1.0,

        # —— 离线/调试 ——
        "dry_run": False,
    }

    random.seed(0)
    run(CONFIG)