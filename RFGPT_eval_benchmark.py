"""
eval_benchmark.py  （修订版：移植 RFGPT-SFT.py 中 ov15/4B 的加载修复）
=================
RF-GPT 复现 —— 在 benchmark 题库上评测训练好的模型（RF-GPT / 或基线 VLM）。
读 benchmark/benchmark.jsonl（由 build_benchmark.py 生成），逐题让模型看谱图+回答，
鲁棒解析输出为预测标签，按论文口径算 exact-match accuracy。

★ 本次相对上一版的关键改动（仅模型加载部分，评测逻辑不变）★
  上一版测试脚本对 ov15(4B, LLaVA-OneVision-1.5) 沿用了简单加载，会在以下几处报错。
  现在把 RFGPT-SFT.py 里已验证的修复搬过来：
    1) CONFIG 键名兼容：同时接受 model_dir 与训练风格的 model_id（之前 CONFIG 写 model_id、
       代码读 model_dir -> KeyError）。
    2) ov15 processor 传 fix_mistral_regex=True（带 TypeError 回退）。
    3) ov15 先用 AutoConfig 补 text_config.pad_token_id，再以 config= 传入 from_pretrained
       （远程建模代码直接读该字段，缺失 -> AttributeError）；LoRA 路径对 base 同样处理。
    4) _from_pretrained 包装：模型不接受 attn_implementation 时自动去掉重试。

指标（对齐论文 Sec.IV）：
  · 每属性 accuracy（解析失败按论文计入错误）。
  · 任务级 accuracy = 该任务下各属性的平均（NRIE/LTEIE/WIFIIE 多属性；WTR/WBOD 单属性）。
  · WTR 额外输出 3x3 混淆矩阵（类比论文 Fig.9）。
  · WBOD 额外按技术(NR/LTE)与标签拆分。

模型加载（与 RFGPT-SFT.py 对齐，两族通用）：
  · model_kind="ov"   -> AutoModelForImageTextToText
  · model_kind="ov15" -> AutoModelForCausalLM + trust_remote_code（+ qwen_vl_utils 抽图）
  · 自动识别 LoRA：若 model_dir 下有 adapter_config.json，则加载 base + PeftModel 套适配器；
    否则按全量/合并权重直接加载。base_model_id 用于 LoRA 时指定基座（默认读 adapter_config）。

推理是 batched + 左 padding + 贪心解码（do_sample=False），结果可复现。

输出：
  <results_dir>/metrics.json        汇总指标
  <results_dir>/predictions.jsonl   每题 raw 输出 + 解析预测 + 对错（便于排错）
  控制台打印一张总表
"""

import os
import json
import argparse
from collections import defaultdict, Counter

import torch
from PIL import Image
from transformers import AutoProcessor

import rf_bench_common as C


DEFAULT_SYSTEM_PROMPT = (
    "You are an RF expert. You are shown a spectrogram of a wideband radio-frequency "
    "recording where the horizontal axis is time and the vertical axis is frequency. "
    "Answer the question about the signal concisely and accurately."
)


# --------------------------------------------------------------------------- #
# 0. from_pretrained 包装：模型不认 attn_implementation 时自动去掉重试           #
#    （与 RFGPT-SFT.py 对齐）                                                    #
# --------------------------------------------------------------------------- #
def _from_pretrained(cls, model_id, load_kwargs):
    try:
        return cls.from_pretrained(model_id, **load_kwargs)
    except (TypeError, ValueError) as e:
        if "attn_implementation" in load_kwargs:
            print(f"[WARN] 该模型不接受 attn_implementation，去掉重试。({e})")
            lk = dict(load_kwargs)
            lk.pop("attn_implementation", None)
            return cls.from_pretrained(model_id, **lk)
        raise


# --------------------------------------------------------------------------- #
# 1. 加载模型 + processor（全量 / LoRA 自动识别）                               #
# --------------------------------------------------------------------------- #
def load_model_and_processor(cfg):
    kind = cfg["model_kind"]
    trust = (kind == "ov15")
    # 键名兼容：旧的 model_dir 与训练脚本风格的 model_id 都接受（之前 CONFIG 写 model_id
    # 而这里读 model_dir 会 KeyError）。命令行 --model_dir 仍可覆盖。
    model_dir = cfg.get("model_dir") or cfg.get("model_id")
    if not model_dir:
        raise KeyError("CONFIG 需要 model_dir（或 model_id）指向训练输出目录")
    dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float16

    is_lora = os.path.exists(os.path.join(model_dir, "adapter_config.json"))

    # processor：LoRA 时优先从适配器目录读（训练时已 save_pretrained 到 output_dir）；
    # 读不到再回退到 base。
    proc_dir = model_dir
    if is_lora and not os.path.exists(os.path.join(model_dir, "preprocessor_config.json")):
        proc_dir = cfg.get("base_model_id") or _lora_base(model_dir)

    # —— 加载 processor（ov15 传 fix_mistral_regex 修分词正则，与训练一致）——
    proc_kwargs = dict(trust_remote_code=trust)
    if kind == "ov15":
        proc_kwargs["fix_mistral_regex"] = True
    try:
        processor = AutoProcessor.from_pretrained(proc_dir, **proc_kwargs)
    except TypeError:
        proc_kwargs.pop("fix_mistral_regex", None)   # 该 processor 不认这个参数，去掉重试
        processor = AutoProcessor.from_pretrained(proc_dir, **proc_kwargs)

    processor.tokenizer.padding_side = "left"      # 生成用左 padding
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    load_kwargs = dict(torch_dtype=dtype, device_map="auto")
    if trust:
        load_kwargs["trust_remote_code"] = True
    if cfg.get("attn_impl"):
        load_kwargs["attn_implementation"] = cfg["attn_impl"]

    def _load_base(model_id):
        lk = dict(load_kwargs)
        # —— ov15 专属：补 text_config.pad_token_id，再通过 config= 传入 ——
        # 远程代码建模时直接读 config.text_config.pad_token_id，而该模型 config.json
        # 没写这个字段 -> AttributeError。先补好再 from_pretrained。（与训练一致）
        if kind == "ov15":
            from transformers import AutoConfig
            hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            pad_id = processor.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = processor.tokenizer.eos_token_id
            if getattr(hf_config, "pad_token_id", None) is None:
                hf_config.pad_token_id = pad_id
            tcfg = getattr(hf_config, "text_config", None)
            if tcfg is not None and getattr(tcfg, "pad_token_id", None) is None:
                tcfg.pad_token_id = pad_id
            lk["config"] = hf_config
            from transformers import AutoModelForCausalLM
            return _from_pretrained(AutoModelForCausalLM, model_id, lk)
        from transformers import AutoModelForImageTextToText
        return _from_pretrained(AutoModelForImageTextToText, model_id, lk)

    if is_lora:
        base_id = cfg.get("base_model_id") or _lora_base(model_dir)
        print(f"[load] 检测到 LoRA 适配器；base = {base_id}")
        base = _load_base(base_id)
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, model_dir)
        model = model.merge_and_unload()           # 合并便于推理（也可不合并）
    else:
        print(f"[load] 加载全量/合并权重：{model_dir}")
        model = _load_base(model_dir)

    model.eval()
    return model, processor, kind


def _lora_base(model_dir):
    with open(os.path.join(model_dir, "adapter_config.json"), "r", encoding="utf-8") as fh:
        return json.load(fh).get("base_model_name_or_path")


# --------------------------------------------------------------------------- #
# 2. 构造与训练一致的对话 + 取图                                                 #
# --------------------------------------------------------------------------- #
def _abs_image(item):
    img = item["image"]
    root = item.get("image_root", "")
    return img if os.path.isabs(img) else os.path.join(root, img)


def build_prompt_and_image(processor, kind, item, system_prompt):
    img_path = _abs_image(item)
    if kind == "ov15":
        img_item = {"type": "image", "image": img_path}
    else:
        img_item = {"type": "image"}
    convo = []
    if system_prompt:
        convo.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    convo.append({"role": "user", "content": [img_item, {"type": "text", "text": item["question"]}]})

    prompt_text = processor.apply_chat_template(convo, add_generation_prompt=True, tokenize=False)

    if kind == "ov15":
        from qwen_vl_utils import process_vision_info
        imgs, _ = process_vision_info(convo)
        image = imgs[0]
    else:
        image = Image.open(img_path).convert("RGB")
    return prompt_text, image


# --------------------------------------------------------------------------- #
# 3. batched 生成                                                               #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate_batch(model, processor, prompts, images, max_new_tokens):
    batch = processor(text=prompts, images=images, padding=True, return_tensors="pt")
    batch = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in batch.items()}
    out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                         num_beams=1, pad_token_id=processor.tokenizer.pad_token_id)
    in_len = batch["input_ids"].shape[1]            # 左 padding -> batch 内输入等长
    gen = out[:, in_len:]
    return processor.tokenizer.batch_decode(gen, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# 4. 主流程                                                                     #
# --------------------------------------------------------------------------- #
def run(cfg):
    # 读题库
    items = []
    with open(cfg["benchmark_jsonl"], "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if cfg.get("only_tasks"):
        items = [it for it in items if it["bench_task"] in cfg["only_tasks"]]
    if cfg.get("limit"):
        items = items[:cfg["limit"]]
    print(f"题库: {len(items)} 题 <- {cfg['benchmark_jsonl']}")

    model, processor, kind = load_model_and_processor(cfg)
    sys_prompt = cfg.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

    os.makedirs(cfg["results_dir"], exist_ok=True)
    pred_path = os.path.join(cfg["results_dir"], "predictions.jsonl")
    fpred = open(pred_path, "w", encoding="utf-8")

    bs = cfg.get("batch_size", 8)
    records = []
    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        prompts, images = [], []
        for it in chunk:
            p, im = build_prompt_and_image(processor, kind, it, sys_prompt)
            prompts.append(p)
            images.append(im)
        outs = generate_batch(model, processor, prompts, images, cfg.get("max_new_tokens", 64))
        for it, raw in zip(chunk, outs):
            raw = (raw or "").strip()
            pred = C.parse_prediction(it["bench_task"], it["attribute"], raw)
            ok = C.is_correct(pred, it["gt"])
            rec = {**it, "raw_output": raw, "pred": pred, "correct": bool(ok)}
            records.append(rec)
            fpred.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fpred.flush()
        done = min(start + bs, len(items))
        if (done // bs) % 10 == 0 or done == len(items):
            acc_so_far = sum(r["correct"] for r in records) / max(1, len(records))
            print(f"  进度 {done}/{len(items)}  累计 acc={acc_so_far:.3f}")
    fpred.close()

    metrics = summarize(records)
    metrics_path = os.path.join(cfg["results_dir"], "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print_report(metrics)
    print(f"\n指标 -> {metrics_path}\n逐题预测 -> {pred_path}")
    return metrics


# --------------------------------------------------------------------------- #
# 5. 汇总指标                                                                   #
# --------------------------------------------------------------------------- #
def _acc(rows):
    n = len(rows)
    return (sum(r["correct"] for r in rows) / n, n) if n else (float("nan"), 0)


def summarize(records):
    # 每 (task, attribute)
    by_attr = defaultdict(list)
    by_task = defaultdict(list)
    for r in records:
        by_attr[(r["bench_task"], r["attribute"])].append(r)
        by_task[r["bench_task"]].append(r)

    attr_acc = {}
    for (t, a), rows in by_attr.items():
        acc, n = _acc(rows)
        # 解析失败率（pred is None）：便于诊断
        unparsed = sum(1 for r in rows if r["pred"] is None) / max(1, n)
        attr_acc[f"{t}/{a}"] = {"acc": acc, "n": n, "unparsed_rate": unparsed}

    # 任务级 = 该任务下各属性 acc 的「均值」（论文 NRIE/WNUC 等是各属性平均；单属性任务即其本身）
    task_acc = {}
    for t, rows in by_task.items():
        attrs = sorted({r["attribute"] for r in rows})
        per = [attr_acc[f"{t}/{a}"]["acc"] for a in attrs]
        macro = sum(per) / len(per) if per else float("nan")
        micro, n = _acc(rows)                       # 另给样本级 micro acc 作参考
        task_acc[t] = {"macro_attr_acc": macro, "micro_acc": micro, "n": n,
                       "attributes": attrs}

    out = {"attribute_acc": attr_acc, "task_acc": task_acc}

    # WTR 混淆矩阵（真值 x 预测；None 归到 "unparsed" 列）
    wtr = [r for r in records if r["bench_task"] == "WTR"]
    if wtr:
        labels = C.TECH_CANDIDATES
        cols = labels + ["unparsed"]
        cm = {tl: {pl: 0 for pl in cols} for tl in labels}
        for r in wtr:
            tl = str(r["gt"])
            pl = r["pred"] if r["pred"] in labels else "unparsed"
            if tl in cm:
                cm[tl][pl] += 1
        out["wtr_confusion"] = {"row=true_col=pred": cm, "labels": labels, "cols": cols}

    # WBOD 按技术 + 按标签
    wbod = [r for r in records if r["bench_task"] == "WBOD"]
    if wbod:
        by_tech, by_label = defaultdict(list), defaultdict(list)
        for r in wbod:
            by_tech[r["dataset"]].append(r)
            by_label[str(r["gt"])].append(r)
        out["wbod_breakdown"] = {
            "by_dataset": {k: {"acc": _acc(v)[0], "n": _acc(v)[1]} for k, v in by_tech.items()},
            "by_label":   {k: {"acc": _acc(v)[0], "n": _acc(v)[1]} for k, v in by_label.items()},
        }

    out["overall_micro_acc"] = _acc(records)[0]
    out["n_total"] = len(records)
    return out


# --------------------------------------------------------------------------- #
# 6. 打印报告                                                                   #
# --------------------------------------------------------------------------- #
def print_report(m):
    print("\n" + "=" * 64)
    print("RF-GPT Benchmark 结果")
    print("=" * 64)
    print(f"{'Task':8s} {'macro-attr acc':>16s} {'micro acc':>12s} {'N':>8s}")
    for t in ["WTR", "NRIE", "LTEIE", "WIFIIE", "WBOD"]:
        if t in m["task_acc"]:
            ta = m["task_acc"][t]
            print(f"{t:8s} {ta['macro_attr_acc']*100:15.2f}% {ta['micro_acc']*100:11.2f}% {ta['n']:8d}")
    print("-" * 64)
    print("每属性 accuracy:")
    for k, v in sorted(m["attribute_acc"].items()):
        print(f"  {k:26s} acc={v['acc']*100:6.2f}%  N={v['n']:5d}  "
              f"unparsed={v['unparsed_rate']*100:5.1f}%")

    if "wtr_confusion" in m:
        cm = m["wtr_confusion"]["row=true_col=pred"]
        cols = m["wtr_confusion"]["cols"]
        print("-" * 64)
        print("WTR 混淆矩阵 (行=真值, 列=预测):")
        header = " " * 10 + "".join(f"{c[:9]:>10s}" for c in cols)
        print(header)
        for tl, row in cm.items():
            print(f"{tl[:9]:>10s}" + "".join(f"{row[c]:>10d}" for c in cols))

    if "wbod_breakdown" in m:
        print("-" * 64)
        print("WBOD 拆分:")
        for k, v in m["wbod_breakdown"]["by_dataset"].items():
            print(f"  [dataset] {k:14s} acc={v['acc']*100:6.2f}%  N={v['n']}")
        for k, v in m["wbod_breakdown"]["by_label"].items():
            print(f"  [label]   {k:14s} acc={v['acc']*100:6.2f}%  N={v['n']}")
    print("-" * 64)
    print(f"Overall micro acc = {m['overall_micro_acc']*100:.2f}%   (N={m['n_total']})")
    print("=" * 64)


# --------------------------------------------------------------------------- #
# 7. 入口                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CONFIG = {
        # —— 待评模型 ——
        "model_kind": "ov",                  # "ov"(默认) / "ov15"
        # "model_dir":  "./model/rfgpt_ov_full_0.5b_nr_lte_wifi",   # 训练输出目录（全量或 LoRA 适配器）
        "model_dir":  "./model/llava-onevision-qwen2-0.5b-ov-hf",

        # "model_kind": "ov15",
        # 训练输出目录（全量或 LoRA 适配器）。键名 model_dir / model_id 都可，代码已兼容。
        # "model_id":  "./model/rfgpt_ov15_lora_4b_nr_lte_wifi",
        # "model_id":  "./model/LLaVA-OneVision-1.5-4B-Instruct",
        "base_model_id": None,               # LoRA 时基座；None=读 adapter_config 里的 base
        "bf16": True,
        "attn_impl": "sdpa",                 # "sdpa"/"flash_attention_2"/None

        # —— 题库 / 输出 ——
        "benchmark_jsonl": "benchmark/benchmark.jsonl",
        # "results_dir":     "benchmark/results_rfgpt_0.5B",
        # "results_dir":     "benchmark/results_rfgpt_4B",
        # "results_dir":     "benchmark/results_lava_4B",
        "results_dir":     "benchmark/results_lava_0.5B",
        "only_tasks":      None,             # 只评部分任务就填 ["WTR","NRIE",...]；None=全部
        "limit":           None,             # 只评前 N 题（调试用）；None=全部

        # —— 生成 ——
        "batch_size":     8,
        "max_new_tokens": 64,
        "system_prompt":  DEFAULT_SYSTEM_PROMPT,
    }
    # 也支持命令行覆盖 model_dir / results_dir（评基线时方便）
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--model_kind", default=None)
    ap.add_argument("--base_model_id", default=None)
    ap.add_argument("--only_tasks", nargs="*", default=None)
    args, _ = ap.parse_known_args()
    if args.model_dir:    CONFIG["model_dir"] = args.model_dir
    if args.results_dir:  CONFIG["results_dir"] = args.results_dir
    if args.model_kind:   CONFIG["model_kind"] = args.model_kind
    if args.base_model_id: CONFIG["base_model_id"] = args.base_model_id
    if args.only_tasks:   CONFIG["only_tasks"] = args.only_tasks

    run(CONFIG)