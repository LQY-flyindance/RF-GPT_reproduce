"""
plot_rfgpt_compare.py
=====================
读取若干模型评测结果（各自 results 目录下的 metrics.json，由 eval_benchmark.py 生成），
仿照 RF-GPT 论文里的对比柱状图，画出：
  1) 每个任务下「每个属性」的准确率分组柱状图（每任务一张）   -> bar_<TASK>_attributes.png
  2) 任务级准确率对比（各任务 macro-attr accuracy）          -> bar_task_macro.png
  3) 整体准确率对比（overall micro accuracy）                 -> bar_overall.png
  4) WTR 混淆矩阵，每个带 wtr_confusion 的模型各一张           -> wtr_confusion_<MODEL>.png

核心四模型固定命名 & 顺序（即图例顺序）：
    LLaVA-0.5B / RF-GPT-0.5B / LLaVA-4B / RF-GPT-4B
另外支持「额外/可选模型」（EXTRA_MODELS）：有 metrics.json 就自动加进图里，没有就静默跳过。
本次新增的非 LLM 视觉 baseline —— ViT-H（vith_nrie_baseline.py 产出）—— 就是这样接入的：
它只评 NRIE，所以只会出现在 NRIE 的属性图、以及任务级对比图的 NRIE 一栏；
不覆盖全部任务的模型不参与「整体准确率」对比（避免单任务 baseline 和全量模型苹果比橘子），
也不会出现在 WTR 混淆矩阵里（它不做 WTR）。

只需要每个目录里的 metrics.json（WTR 混淆矩阵也在 metrics.json 的 "wtr_confusion" 字段里，
不需要 predictions.jsonl）。

依赖：matplotlib, numpy      ——  pip install matplotlib numpy
运行：python plot_rfgpt_compare.py     （先把下面 MODELS / EXTRA_MODELS 的路径核对成你机器上的真实路径）
"""

import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")            # 无显示环境也能存图
import matplotlib.pyplot as plt


# ======================= 改成你的真实路径（顺序即图例顺序）======================= #
# 核心模型：metrics.json 必须存在（缺了会报错，避免静默画出残缺的图）。
MODELS = [
    ("LLaVA-0.5B",  "benchmark/results_lava_0.5B"),
    ("RF-GPT-0.5B", "benchmark/results_rfgpt"),
    ("LLaVA-4B",    "benchmark/results_lava_4B"),
    ("RF-GPT-4B",   "benchmark/results_rfgpt_4B"),
]

# 额外/可选模型：有 metrics.json 才加入，没有就跳过（不报错）。
# ViT-H 由 vith_nrie_baseline.py 写到 benchmark/results_vith_nrie/metrics.json（默认路径已对齐）。
# 想加别的非 LLM baseline，照这个格式往里加即可。
EXTRA_MODELS = [
    ("ViT-H", "benchmark/results_vith_nrie"),
]

OUT_DIR = "benchmark/figures"

# 配色：红=基座 VLM，蓝=RF-GPT；浅=0.5B，深=4B；绿=非 LLM 视觉 baseline(ViT)
COLORS = {
    "LLaVA-0.5B":  "#F2A6A6",
    "RF-GPT-0.5B": "#A6CEE3",
    "LLaVA-4B":    "#D6604D",
    "RF-GPT-4B":   "#2C7FB8",
    "ViT-H":       "#4DAF4A",
}

# 任务展示顺序（metrics 里没有的任务会自动跳过）
TASK_ORDER = ["WTR", "NRIE", "LTEIE", "WIFIIE", "WBOD"]
# =============================================================================== #


def _color(name):
    return COLORS.get(name, None)


def load_metrics(path):
    fp = os.path.join(path, "metrics.json")
    if not os.path.isfile(fp):
        raise FileNotFoundError(
            f"找不到 {fp}\n  -> 核对 MODELS 里的路径，确保该 results 目录下有 metrics.json。")
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# 通用分组柱状图（仿论文：分组、柱顶数值、0-100 轴、顶部图例）                     #
# --------------------------------------------------------------------------- #
def grouped_bar(categories, series, title, ylabel, out_png,
                ylim=(0, 100), value_fmt="{:.1f}"):
    """categories: x 轴类别; series: [(模型名, [百分比值,...]), ...]，每条与 categories 等长。"""
    n_groups = len(categories)
    n_series = len(series)
    x = np.arange(n_groups)
    total_w = 0.82
    bar_w = total_w / max(n_series, 1)

    # 类别名较长时旋转
    long_label = any(len(str(c)) > 5 for c in categories)
    rot, ha = (18, "right") if long_label else (0, "center")

    fig, ax = plt.subplots(figsize=(max(7.2, 1.8 * n_groups + 2.2), 5.2))
    for i, (name, vals) in enumerate(series):
        offset = (i - (n_series - 1) / 2.0) * bar_w
        bars = ax.bar(x + offset, vals, bar_w, label=name, color=_color(name),
                      edgecolor="black", linewidth=0.4, zorder=3)
        for b, v in zip(bars, vals):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            ax.annotate(value_fmt.format(v),
                        (b.get_x() + b.get_width() / 2.0, v),
                        ha="center", va="bottom", fontsize=7, rotation=90,
                        xytext=(0, 2), textcoords="offset points")

    # 顶部留白：y 轴刻度只到 100，100 以上留空给竖排的柱顶数值，避免压到标题/图例
    top = ylim[1]
    ax.set_ylim(ylim[0], top * 1.18)
    ax.set_yticks(np.arange(ylim[0], top + 1, 20))

    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in categories], rotation=rot, ha=ha)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    # 图例最多一行放 5 个（兼容加入 ViT 后的 5 模型）
    ax.legend(ncol=min(n_series, 5), fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_png}")


# --------------------------------------------------------------------------- #
# 取数小工具                                                                    #
# --------------------------------------------------------------------------- #
def task_attrs(metrics, names, task):
    """所有模型在该任务下属性的并集（保持出现顺序）。"""
    attrs = []
    for n in names:
        ta = metrics[n].get("task_acc", {}).get(task)
        if ta:
            for a in ta.get("attributes", []):
                if a not in attrs:
                    attrs.append(a)
    return attrs


def has_task(metrics, name, task):
    """该模型是否评了这个任务。"""
    return metrics[name].get("task_acc", {}).get(task) is not None


def attr_acc(metrics, name, task, attr):
    d = metrics[name].get("attribute_acc", {}).get(f"{task}/{attr}")
    return 100.0 * d["acc"] if d else float("nan")


def task_macro(metrics, name, task):
    ta = metrics[name].get("task_acc", {}).get(task)
    return 100.0 * ta["macro_attr_acc"] if ta else float("nan")


def overall_acc(metrics, name):
    v = metrics[name].get("overall_micro_acc")
    return 100.0 * v if v is not None else float("nan")


# --------------------------------------------------------------------------- #
# WTR 混淆矩阵（每模型一张，共享 vmax）                                          #
# --------------------------------------------------------------------------- #
def get_confusion(metrics, name):
    wc = metrics[name].get("wtr_confusion")
    if not wc:
        return None
    cm = wc["row=true_col=pred"]
    labels = wc["labels"]
    cols = wc["cols"]
    mat = np.array([[cm.get(tl, {}).get(c, 0) for c in cols] for tl in labels], dtype=float)
    return labels, cols, mat


def plot_confusion(name, labels, cols, mat, vmax, out_png):
    fig, ax = plt.subplots(figsize=(1.05 * len(cols) + 2.0, 1.0 * len(labels) + 1.8))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(vmax, 1), aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"WTR confusion — {name}")
    thr = max(vmax, 1) * 0.5
    for i in range(len(labels)):
        for j in range(len(cols)):
            v = int(mat[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_png}")


# --------------------------------------------------------------------------- #
# 控制台汇总表                                                                  #
# --------------------------------------------------------------------------- #
def print_summary(metrics, names, present_tasks, overall_names):
    print("\n==== 数值汇总（%）====")
    head = f"{'model':14s}" + "".join(f"{t:>9s}" for t in present_tasks) + f"{'Overall':>10s}"
    print(head)
    for n in names:
        row = f"{n:14s}"
        for t in present_tasks:
            v = task_macro(metrics, n, t)
            row += f"{v:>9.2f}" if not np.isnan(v) else f"{'-':>9s}"
        # Overall 只对纳入整体对比的模型显示，其余给 "-"
        if n in overall_names:
            ov = overall_acc(metrics, n)
            row += f"{ov:>10.2f}" if not np.isnan(ov) else f"{'-':>10s}"
        else:
            row += f"{'-':>10s}"
        print(row)
    print("（任务列=该任务各属性的 macro 平均；Overall=overall micro acc，仅纳入覆盖全部任务的模型）\n")


# --------------------------------------------------------------------------- #
# 主流程                                                                        #
# --------------------------------------------------------------------------- #
def main(models=MODELS, extra_models=EXTRA_MODELS, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

    # 核心模型：metrics.json 必须存在（缺了直接报错）
    core_names = [n for n, _ in models]
    metrics = {n: load_metrics(p) for n, p in models}

    # 额外/可选模型（如非 LLM 的 ViT NRIE baseline）：有 metrics.json 才加入，没有就跳过
    extra_names = []
    for n, p in (extra_models or []):
        fp = os.path.join(p, "metrics.json")
        if os.path.isfile(fp):
            metrics[n] = load_metrics(p)
            extra_names.append(n)
            print(f"[extra] 加入额外模型 {n}  <- {fp}")
        else:
            print(f"[extra] 跳过 {n}：未找到 {fp}（还没跑 vith_nrie_baseline.py？）")

    names = core_names + extra_names           # 图例顺序：核心在前，额外在后
    present_tasks = [t for t in TASK_ORDER
                     if any(has_task(metrics, n, t) for n in names)]

    # 整体对比只纳入核心全量模型（额外的单任务 baseline 不参与，避免苹果比橘子）
    overall_names = [n for n in core_names if not np.isnan(overall_acc(metrics, n))]

    # 1) 每任务：各属性准确率对比（只画真正评了该任务的模型，避免空柱占位）
    for task in present_tasks:
        attrs = task_attrs(metrics, names, task)
        if not attrs:
            continue
        chart_names = [n for n in names if has_task(metrics, n, task)]
        series = [(n, [attr_acc(metrics, n, task, a) for a in attrs]) for n in chart_names]
        grouped_bar(attrs, series,
                    title=f"{task}: per-attribute accuracy",
                    ylabel="Accuracy (%)",
                    out_png=os.path.join(out_dir, f"bar_{task}_attributes.png"))

    # 2) 任务级（macro-attr）对比：所有模型一起；某模型没评的任务，其对应柱位留空
    if present_tasks:
        series = [(n, [task_macro(metrics, n, t) for t in present_tasks]) for n in names]
        grouped_bar(present_tasks, series,
                    title="Per-task accuracy (macro over attributes)",
                    ylabel="Accuracy (%)",
                    out_png=os.path.join(out_dir, "bar_task_macro.png"))

    # 3) 整体准确率对比（单组柱）：只画 overall_names（覆盖全部任务的模型）
    if overall_names:
        overall = [overall_acc(metrics, n) for n in overall_names]
        fig, ax = plt.subplots(figsize=(max(6.2, 1.3 * len(overall_names) + 2.0), 5.0))
        x = np.arange(len(overall_names))
        bars = ax.bar(x, overall, 0.6, color=[_color(n) for n in overall_names],
                      edgecolor="black", linewidth=0.4, zorder=3)
        for b, v in zip(bars, overall):
            if not np.isnan(v):
                ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2.0, v),
                            ha="center", va="bottom", fontsize=9,
                            xytext=(0, 1), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels(overall_names, rotation=15, ha="right")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 118)               # 顶部留白，避免 ~100% 的柱顶数值贴住标题
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_title("Overall accuracy (micro)", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "bar_overall.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {os.path.join(out_dir, 'bar_overall.png')}")
    else:
        print("[info] 没有覆盖全部任务、带 overall_micro_acc 的模型，跳过 overall 柱状图。")

    # 4) WTR 混淆矩阵：只给带 wtr_confusion 的模型画（ViT 不做 WTR，自然不在此列）
    confs = {n: get_confusion(metrics, n) for n in names}
    conf_names = [n for n in names if confs[n] is not None]
    if conf_names:
        vmax = max(confs[n][2].max() for n in conf_names)
        for n in conf_names:
            labels, cols, mat = confs[n]
            safe = n.replace("/", "_").replace(" ", "_")
            plot_confusion(n, labels, cols, mat, vmax,
                           os.path.join(out_dir, f"wtr_confusion_{safe}.png"))
    else:
        print("[info] 没有任何模型带 wtr_confusion，跳过混淆矩阵。")

    print_summary(metrics, names, present_tasks, overall_names)
    print(f"全部图已输出到目录：{out_dir}")


if __name__ == "__main__":
    main()