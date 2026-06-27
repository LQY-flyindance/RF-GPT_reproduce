"""
build_benchmark.py
=================
RF-GPT 复现 —— 用「持久化的 test 划分」构建 benchmark 题库（VQA），覆盖五个任务：
    WTR / NRIE / LTEIE / WIFIIE / WBOD
对应论文 Sec.III-C「Benchmark Constructions」。

设计（最贴论文，且适配你受控版数据集）：
  · 题目只来自 test 场景（由 split_dataset.ensure_splits 持久化，确保与训练集严格隔离）。
  · 每题的 ground-truth 直接从 meta(JSON) 确定性推导（rf_bench_common.gt_labels），
    = 仿真器的完美标签，而非依赖 LLM 生成的答案文本（论文式 exact GT）。
  · 题面用论文风格的强约束提示词（声明这是 RF 谱图、给候选集、要求简短可机器解析的答案）。
  · 评测指标（在 eval_benchmark.py 里算）：每属性 exact-match accuracy，
    任务级取其属性平均；WTR 另出 3x3 混淆矩阵（类比论文 Fig.9）。

与论文的差异（因你的数据集更简单、变量更少，已据实调整）：
  · WTR 只评技术三分类（你的链路恒为 DL，wtr_tech_link 已注释掉）。
  · NRIE 去掉 CSI-RS/SRS（数据集 CSI-RS 恒关、无上行），保留 num_ues/scs/ssb_pattern。
  · WBOD 用 WBOD-Easy 全局标签，且仅 NR+LTE（WiFi 无 overlap_global_label）；本数据集不出现 both。
  · WIFIIE 含 num_users（即论文 WNUC）/num_packets/packet_duration/ofdma。

输出：
  benchmark/benchmark.jsonl   每行一题：
    {id, dataset, waveform_id, image, image_root, bench_task, attribute,
     question, candidates, gt}
  benchmark/benchmark_stats.json   每任务/属性题数 + 标签分布
"""

import os
import json
from collections import Counter, defaultdict

from RFGPT_split_dataset import ensure_splits, scene_set, dataset_name
import rf_bench_common as C


def build(cfg):
    # 1) 保证划分存在（与训练共用同一 manifest -> test 集一致）
    manifest = ensure_splits(cfg["datasets"], out_dir=cfg["splits_out_dir"],
                             ratios=tuple(cfg["ratios"]), seed=cfg["seed"], verbose=True)

    items = []
    n_id = 0
    per_task_attr = Counter()
    label_dist = defaultdict(Counter)
    missing_meta = 0

    # 2) 遍历每个数据集的 test 场景 -> 读 meta -> 造题
    for ds in cfg["datasets"]:
        root = ds.get("dataset_root") or os.path.dirname(os.path.abspath(ds["instructions_jsonl"]))
        name = ds.get("name") or dataset_name(root)
        test_ids = sorted(scene_set(manifest, name, "test"))
        for wid in test_ids:
            try:
                meta = C.load_meta(root, wid)
            except FileNotFoundError:
                missing_meta += 1
                continue

            image_rel = meta.get("spectrogram_path", f"spec/{wid}.png")
            gts = C.gt_labels(meta)
            for (bench_task, attribute), gt in gts.items():
                # benchmark 任务过滤（默认全开；可在 CONFIG 里 only_tasks 限定）
                if cfg.get("only_tasks") and bench_task not in cfg["only_tasks"]:
                    continue
                n_id += 1
                items.append({
                    "id": f"{name}-{wid}-{bench_task}-{attribute}-{n_id:06d}",
                    "dataset": name,
                    "waveform_id": wid,
                    "image": image_rel,                 # 相对 image_root，如 spec/xxx.png
                    "image_root": root,                 # 与训练一致：图像相对此根解析
                    "bench_task": bench_task,
                    "attribute": attribute,
                    "question": C.question_for(bench_task, attribute),
                    "candidates": C.candidates_for(bench_task, attribute),
                    "gt": gt,
                })
                per_task_attr[(bench_task, attribute)] += 1
                label_dist[(bench_task, attribute)][str(gt)] += 1

    # 3) 写题库 + 统计
    out = cfg["out"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    stats = {
        "n_items": len(items),
        "per_task_attribute": {f"{t}/{a}": c for (t, a), c in sorted(per_task_attr.items())},
        "label_distribution": {f"{t}/{a}": dict(d) for (t, a), d in sorted(label_dist.items())},
        "missing_meta": missing_meta,
    }
    stats_path = os.path.join(os.path.dirname(os.path.abspath(out)), "benchmark_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    # 4) 打印汇总
    print(f"\n===== benchmark 构建完成：{len(items)} 题 -> {out} =====")
    bytask = Counter()
    for (t, a), c in per_task_attr.items():
        bytask[t] += c
    for t in ["WTR", "NRIE", "LTEIE", "WIFIIE", "WBOD"]:
        if bytask.get(t):
            print(f"  {t:7s}: {bytask[t]:5d} 题")
    print("  --- 每属性题数 ---")
    for (t, a), c in sorted(per_task_attr.items()):
        print(f"    {t}/{a:16s}: {c:5d}   标签分布 {dict(label_dist[(t,a)])}")
    if missing_meta:
        print(f"  [warn] 有 {missing_meta} 个 test 场景缺 meta JSON，已跳过。")
    print(f"  统计写入 {stats_path}")
    return items


if __name__ == "__main__":
    CONFIG = {
        # 与训练脚本一致的三个数据集
        "datasets": [
            {"instructions_jsonl": "dataset_nr/instructions.jsonl",   "dataset_root": "dataset_nr"},
            {"instructions_jsonl": "dataset_lte/instructions.jsonl",  "dataset_root": "dataset_lte"},
            {"instructions_jsonl": "dataset_wifi/instructions.jsonl", "dataset_root": "dataset_wifi"},
        ],
        # 划分参数：必须与训练时一致（否则 test 集对不上）
        "splits_out_dir": "splits",
        "ratios": (0.8, 0.1, 0.1),
        "seed":   0,

        "out": "benchmark/benchmark.jsonl",
        # 只造部分任务的题就填，例如 ["WTR","WBOD"]；None=全部五个
        "only_tasks": None,
    }
    build(CONFIG)
