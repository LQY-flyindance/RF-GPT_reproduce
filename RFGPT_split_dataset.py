"""
split_dataset.py
=================
RF-GPT 复现 —— 数据集划分（train / val / test = 8 : 1 : 1）。

★ 为什么必须「按场景(waveform_id)」划分，而不是「按指令行」划分 ★
  gen_SFT_*.py 对**同一个谱图(scene)**会生成多条指令（每个任务约 3 条不同问法）。如果按行随机
  划分，同一张 spec/xxx.png 会同时落到 train 和 test —— 模型在训练时已经见过那张谱图，benchmark
  就被泄漏了。所以这里按 waveform_id 分组，**一个场景的所有指令整体进同一个 split**。

★ 为什么把划分结果「持久化到磁盘」并做指纹校验 ★
  训练脚本和 benchmark 脚本必须用**完全相同**的 test 集，否则测试集隔离无从谈起。做法：
  把每个数据集的 train/val/test 场景列表写进 splits/manifest.json，并记录 (ratios, seed,
  场景数, 场景指纹)。任何一方调用 ensure_splits() 时：
    · 若 manifest 已存在且指纹匹配 -> 直接复用（保证两边一致、可复现）；
    · 若数据变了（指纹不匹配）或 force=True -> 重新划分并改写 manifest（并打印警告）。
  同时把每个 split 落成 splits/<name>/{train,val,test}.jsonl，训练/评测直接读这些文件即可。

用法（独立运行；也被 RFGPT-SFT.py 和 build_benchmark.py 自动调用）：
  python split_dataset.py
  （参数在文件底部 CONFIG；默认划分 dataset_nr / dataset_lte / dataset_wifi 三个数据集）

输出：
  splits/manifest.json                      # 每个数据集的 train/val/test 场景列表 + 指纹
  splits/<name>/train.jsonl                 # 训练集（该数据集 train 场景的全部指令行）
  splits/<name>/val.jsonl                   # 验证集
  splits/<name>/test.jsonl                  # 测试集（benchmark 用）
  其中 <name> = 数据集根目录的 basename，例如 dataset_nr。
"""

import os
import json
import math
import random
import hashlib


# --------------------------------------------------------------------------- #
# 0. 小工具                                                                     #
# --------------------------------------------------------------------------- #
def _read_jsonl(path):
    recs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def _write_jsonl(path, recs):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _scene_id(rec):
    """取一条指令记录所属的场景 id。优先 waveform_id；退化到 image 文件名(去扩展名)。"""
    wid = rec.get("waveform_id")
    if wid:
        return str(wid)
    img = rec.get("image") or rec.get("spectrogram_path") or rec.get("image_path") or ""
    return os.path.splitext(os.path.basename(img))[0]


def _fingerprint(scene_ids):
    """对「该数据集的全部场景 id 集合」做指纹：用于检测数据是否变化。"""
    s = "\n".join(sorted(set(scene_ids)))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def dataset_name(dataset_root):
    """数据集名 = 根目录 basename（如 dataset_nr）。用作 splits/<name>/ 子目录名。"""
    return os.path.basename(os.path.abspath(dataset_root.rstrip("/")))


def split_file_path(out_dir, name, which):
    return os.path.join(out_dir, name, f"{which}.jsonl")


# --------------------------------------------------------------------------- #
# 1. 单个数据集的场景级划分                                                     #
# --------------------------------------------------------------------------- #
def _partition_scenes(scene_ids, ratios, seed):
    """把场景 id 列表洗牌后按 ratios 切成 (train, val, test)。
    采用 floor 切点（简单、单调）；对很小的数据集会优雅退化（可能 val/test 为空，会被上层告警）。"""
    scenes = sorted(set(scene_ids))            # 先排序：保证洗牌前的输入顺序与平台无关
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n = len(scenes)
    r_train, r_val, _r_test = ratios
    cut1 = int(math.floor(n * r_train))
    cut2 = int(math.floor(n * (r_train + r_val)))
    return scenes[:cut1], scenes[cut1:cut2], scenes[cut2:]


def _split_one(ds, ratios, seed):
    """读 instructions.jsonl -> 按场景划分 -> 返回 (entry_dict, recs_by_scene)。
    entry_dict 进 manifest；recs_by_scene 供写各 split 文件。"""
    jsonl = ds["instructions_jsonl"]
    recs = _read_jsonl(jsonl)
    recs_by_scene = {}
    for r in recs:
        recs_by_scene.setdefault(_scene_id(r), []).append(r)
    scene_ids = list(recs_by_scene.keys())

    train_s, val_s, test_s = _partition_scenes(scene_ids, ratios, seed)
    entry = {
        "name": ds["name"],
        "instructions_jsonl": os.path.abspath(jsonl),
        "dataset_root": os.path.abspath(ds["dataset_root"]),
        "n_lines": len(recs),
        "n_scenes": len(scene_ids),
        "scene_fingerprint": _fingerprint(scene_ids),
        "train_scenes": train_s,
        "val_scenes": val_s,
        "test_scenes": test_s,
    }
    return entry, recs_by_scene


# --------------------------------------------------------------------------- #
# 2. ensure_splits：核心入口（幂等 + 指纹校验）                                  #
# --------------------------------------------------------------------------- #
def ensure_splits(datasets, out_dir="splits", ratios=(0.8, 0.1, 0.1), seed=0,
                  force=False, verbose=True):
    """保证每个数据集都有 train/val/test 划分，并写好 splits/<name>/{train,val,test}.jsonl。

    datasets: [{"name":..., "instructions_jsonl":..., "dataset_root":...}, ...]
              name 省略时取 basename(dataset_root)；dataset_root 省略时取 instructions_jsonl 所在目录。
    返回: manifest dict（含所有数据集的场景划分）。
    幂等性: manifest 已存在且 (ratios/seed/场景指纹) 匹配 -> 复用；否则重算并改写。
    """
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")

    # 规整 datasets：补全 name / dataset_root
    norm = []
    for ds in datasets:
        jsonl = ds["instructions_jsonl"]
        root = ds.get("dataset_root") or os.path.dirname(os.path.abspath(jsonl))
        name = ds.get("name") or dataset_name(root)
        norm.append({"name": name, "instructions_jsonl": jsonl, "dataset_root": root})

    # 读旧 manifest（若有）
    manifest = {"version": 1, "ratios": list(ratios), "seed": seed, "datasets": {}}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("ratios") == list(ratios) and old.get("seed") == seed:
                manifest = old
            elif verbose:
                print(f"[split] ratios/seed 与旧 manifest 不一致 -> 全部重新划分。")
        except Exception as e:  # noqa
            if verbose:
                print(f"[split] 读取旧 manifest 失败({e}) -> 重新划分。")

    changed = False
    for ds in norm:
        name = ds["name"]
        # 先读当前数据，算指纹，判断是否需要重算
        recs = _read_jsonl(ds["instructions_jsonl"])
        recs_by_scene = {}
        for r in recs:
            recs_by_scene.setdefault(_scene_id(r), []).append(r)
        cur_fp = _fingerprint(list(recs_by_scene.keys()))

        old_entry = manifest["datasets"].get(name)
        reuse = (not force) and old_entry is not None and \
                old_entry.get("scene_fingerprint") == cur_fp and \
                os.path.abspath(old_entry.get("instructions_jsonl", "")) == os.path.abspath(ds["instructions_jsonl"])

        if reuse:
            entry = old_entry
            if verbose:
                print(f"[split] 复用已有划分: {name} "
                      f"(train/val/test = {len(entry['train_scenes'])}/"
                      f"{len(entry['val_scenes'])}/{len(entry['test_scenes'])} 场景)")
        else:
            entry, recs_by_scene = _split_one(ds, ratios, seed)
            manifest["datasets"][name] = entry
            changed = True
            if verbose:
                print(f"[split] 新划分: {name} | 场景 {entry['n_scenes']} / 指令 {entry['n_lines']} | "
                      f"train/val/test = {len(entry['train_scenes'])}/"
                      f"{len(entry['val_scenes'])}/{len(entry['test_scenes'])} 场景")
            for which in ("train", "val", "test"):
                if len(entry[f"{which}_scenes"]) == 0:
                    print(f"  [warn] {name} 的 {which} 集为空（数据太少？）。")

        # 无论是否复用，都保证三个 split 文件存在（缺了就用记录的场景列表补写）
        for which in ("train", "val", "test"):
            fp = split_file_path(out_dir, name, which)
            if (not os.path.exists(fp)) or (not reuse):
                want = set(entry[f"{which}_scenes"])
                lines = [r for sid in want for r in recs_by_scene.get(sid, [])]
                _write_jsonl(fp, lines)

    if changed or (not os.path.exists(manifest_path)):
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        if verbose:
            print(f"[split] manifest 写入 {manifest_path}")

    return manifest


# --------------------------------------------------------------------------- #
# 3. 便捷读取                                                                   #
# --------------------------------------------------------------------------- #
def scene_set(manifest, name, which):
    """取某数据集某 split 的场景 id 集合。"""
    return set(manifest["datasets"][name][f"{which}_scenes"])


def datasets_from_train_sets(train_sets):
    """把 RFGPT-SFT.py 的 train_sets ([{"jsonl","image_root"},...]) 转成 ensure_splits 需要的格式。"""
    out = []
    for d in train_sets:
        jsonl = d["jsonl"]
        root = d.get("image_root") or os.path.dirname(os.path.abspath(jsonl))
        out.append({"name": dataset_name(root), "instructions_jsonl": jsonl, "dataset_root": root})
    return out


# --------------------------------------------------------------------------- #
# 4. 入口                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CONFIG = {
        # 三个数据集：instructions_jsonl + dataset_root（meta/ 与 spec/ 所在目录）
        "datasets": [
            {"instructions_jsonl": "dataset_nr/instructions.jsonl",   "dataset_root": "dataset_nr"},
            {"instructions_jsonl": "dataset_lte/instructions.jsonl",  "dataset_root": "dataset_lte"},
            {"instructions_jsonl": "dataset_wifi/instructions.jsonl", "dataset_root": "dataset_wifi"},
        ],
        "out_dir": "splits",
        "ratios":  (0.8, 0.1, 0.1),   # train : val : test
        "seed":    0,
        "force":   False,             # True=忽略已有 manifest，强制重新划分
    }
    m = ensure_splits(CONFIG["datasets"], out_dir=CONFIG["out_dir"],
                      ratios=CONFIG["ratios"], seed=CONFIG["seed"], force=CONFIG["force"])
    print("\n===== 划分汇总 =====")
    for name, e in m["datasets"].items():
        print(f"{name:14s} | 场景 {e['n_scenes']:5d} | "
              f"train {len(e['train_scenes']):5d} / val {len(e['val_scenes']):5d} / "
              f"test {len(e['test_scenes']):5d}")
