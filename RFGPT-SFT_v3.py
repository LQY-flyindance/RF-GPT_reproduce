"""
RFGPT-SFT.py  （修订版：加入 8:1:1 场景级划分 + 验证集）
=================
RF-GPT 复现 —— 第四步：把一个 LLaVA 式多模态 LLM 在 RF 合成指令数据上做领域 SFT。

★ 本次相对上一版的关键改动 ★
  原脚本把 instructions.jsonl 的**全部样本**都拿去训练。本版改为：
    1) 调用 split_dataset.ensure_splits()，对每个数据集**按场景(waveform_id)** 做
       train:val:test = 8:1:1 的随机划分，并**持久化**到 splits/（含 manifest）。
    2) **只用 train 划分训练，用 val 划分在训练中算 eval loss**；test 划分留给 benchmark
       （build_benchmark.py / eval_benchmark.py 读同一份 manifest -> 测试集严格隔离）。
  为什么按「场景」而不是「指令行」划分：每张谱图(scene)有多条指令，按行划分会让同一张图
  同时出现在 train 和 test，造成 benchmark 泄漏。详见 split_dataset.py 顶部说明。

★ 多数据集混训（NR + LTE + WiFi 一起训）★
  训练只用每条样本的 image / instruction / answer；task_type 不参与训练，所以三套数据可直接混。
  各数据集图像相对各自 image_root 解析（split 文件里 image 仍是 spec/xxx.png）。

论文要点（保持）：LLaVA 结构(视觉编码器+适配器+解码器 LLM)在 RF 谱图指令上做 SFT；
  谱图当普通图像；监督只加在 answer token 上；损失=标准 autoregressive CE。

================== 选哪个模型（10B 以内，一大一小，二选一族）==================
A) model_kind="ov"   —— LLaVA-OneVision（HF 原生支持，默认按此族编写/验证）
     大: llava-hf/llava-onevision-qwen2-7b-ov-hf  / 小: ...-0.5b-ov-hf
B) model_kind="ov15" —— LLaVA-OneVision-1.5（更强，Qwen2.5-VL 式，需 trust_remote_code + qwen_vl_utils）
     大: lmms-lab/LLaVA-OneVision-1.5-8B-Instruct / 小: ...-4B-Instruct

这份脚本未在本机实跑（容器无 GPU/网络/权重）。请在你的 H200 上跑。
"""

import os
import json

import torch
from torch.utils.data import Dataset
from PIL import Image

from transformers import AutoProcessor, Trainer, TrainingArguments

# 复用划分逻辑（与 benchmark 共用同一 manifest，保证 test 集一致）
from RFGPT_split_dataset import ensure_splits, datasets_from_train_sets, split_file_path, scene_set


DEFAULT_SYSTEM_PROMPT = (
    "You are an RF expert. You are shown a spectrogram of a wideband radio-frequency "
    "recording where the horizontal axis is time and the vertical axis is frequency. "
    "Answer the question about the signal concisely and accurately."
)

# 视觉子模块名（用于冻结视觉塔 / 跨家族通用）
VISION_MARKERS = ("vision_tower", "vision_model", "visual", "vit", "image_encoder")


# --------------------------------------------------------------------------- #
# 1. 数据集：每行一条 (image, instruction, answer)                              #
# --------------------------------------------------------------------------- #
class RFInstructionDataset(Dataset):
    def __init__(self, train_sets, processor, system_prompt, model_kind):
        # train_sets: [(jsonl_path, image_root), ...]  支持多个数据集（NR + LTE + WiFi 一起训）
        self.records = []
        for jsonl_path, image_root in train_sets:
            if not os.path.exists(jsonl_path):
                print(f"[warn] split 文件不存在，跳过：{jsonl_path}")
                continue
            with open(jsonl_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        rec["_image_root"] = image_root   # 记住来自哪个数据集根目录
                        self.records.append(rec)
        self.processor = processor
        self.system_prompt = system_prompt
        self.model_kind = model_kind

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _image_path_field(rec):
        for k in ("image", "spectrogram_path", "image_path"):
            if rec.get(k):
                return rec[k]
        raise KeyError(f"记录缺图像路径字段(image/spectrogram_path/image_path): {rec}")

    def _conversations(self, img_path, instruction, answer):
        if self.model_kind == "ov15":
            img_item = {"type": "image", "image": img_path}
        else:
            img_item = {"type": "image"}
        user_content = [img_item, {"type": "text", "text": str(instruction)}]
        prompt_convo = []
        if self.system_prompt:
            prompt_convo.append({"role": "system",
                                 "content": [{"type": "text", "text": self.system_prompt}]})
        prompt_convo.append({"role": "user", "content": user_content})
        full_convo = prompt_convo + [{"role": "assistant",
                                      "content": [{"type": "text", "text": str(answer)}]}]
        return prompt_convo, full_convo

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_rel = self._image_path_field(rec)
        image_root = rec.get("_image_root", "")
        img_path = img_rel if os.path.isabs(img_rel) else os.path.join(image_root, img_rel)

        prompt_convo, full_convo = self._conversations(img_path, rec["instruction"], rec["answer"])
        prompt_text = self.processor.apply_chat_template(
            prompt_convo, add_generation_prompt=True, tokenize=False)
        full_text = self.processor.apply_chat_template(
            full_convo, add_generation_prompt=False, tokenize=False)

        if self.model_kind == "ov15":
            from qwen_vl_utils import process_vision_info
            image_inputs, _ = process_vision_info(full_convo)
            images = image_inputs
        else:
            images = [Image.open(img_path).convert("RGB")]

        return {"prompt_text": prompt_text, "full_text": full_text, "images": images}


# --------------------------------------------------------------------------- #
# 2. Collator：整批 tokenize+预处理，并把 prompt 段 label 屏蔽成 -100            #
# --------------------------------------------------------------------------- #
class DataCollatorRFGPT:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        images = [im for f in features for im in f["images"]]
        full_texts = [f["full_text"] for f in features]

        batch = self.processor(text=full_texts, images=images,
                               padding=True, return_tensors="pt")

        labels = batch["input_ids"].clone()
        for i, f in enumerate(features):
            p = self.processor(text=[f["prompt_text"]], images=f["images"],
                               return_tensors="pt")
            plen = p["input_ids"].shape[1]
            labels[i, :plen] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


# --------------------------------------------------------------------------- #
# 3. 模型 + processor 装载                                                      #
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


def build_model_and_processor(cfg):
    kind = cfg["model_kind"]
    trust = (kind == "ov15")

    # —— 加载 processor（ov15 传 fix_mistral_regex 修分词正则）——
    proc_kwargs = dict(trust_remote_code=trust)
    if kind == "ov15":
        proc_kwargs["fix_mistral_regex"] = True
    try:
        processor = AutoProcessor.from_pretrained(cfg["model_id"], **proc_kwargs)
    except TypeError:
        proc_kwargs.pop("fix_mistral_regex", None)   # 该 processor 不认这个参数，去掉重试
        processor = AutoProcessor.from_pretrained(cfg["model_id"], **proc_kwargs)

    processor.tokenizer.padding_side = "right"   # 训练右 padding（推理才左 padding）
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # —— image processor 尺寸/像素设置 ——
    if kind == "ov" and cfg.get("resize", 0):
        try:
            r = int(cfg["resize"])
            processor.image_processor.size = {"height": r, "width": r}
            processor.image_processor.image_grid_pinpoints = [[r, r]]
        except Exception as e:  # noqa
            print(f"[WARN] resize 设置部分失败（可忽略）：{e}")
    if kind == "ov15" and cfg.get("max_pixels", 0):
        try:
            processor.image_processor.max_pixels = int(cfg["max_pixels"])
        except Exception as e:  # noqa
            print(f"[WARN] max_pixels 设置失败（可忽略）：{e}")

    # —— 先拼好 load_kwargs ——
    dtype = torch.bfloat16 if cfg["bf16"] else torch.float16
    load_kwargs = dict(torch_dtype=dtype)   # transformers v5 若报错改 dtype=dtype
    if trust:
        load_kwargs["trust_remote_code"] = True
    if cfg.get("attn_impl"):
        load_kwargs["attn_implementation"] = cfg["attn_impl"]

    if cfg["train_mode"] == "qlora":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        load_kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}

    # —— ov15 专属：补 text_config.pad_token_id，再通过 config= 传入 ——
    # 远程代码建模时直接读 config.text_config.pad_token_id，而该模型 config.json
    # 没写这个字段 -> AttributeError。先补好再 from_pretrained。
    if kind == "ov15":
        from transformers import AutoConfig
        hf_config = AutoConfig.from_pretrained(cfg["model_id"], trust_remote_code=True)
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id
        if getattr(hf_config, "pad_token_id", None) is None:
            hf_config.pad_token_id = pad_id
        tcfg = getattr(hf_config, "text_config", None)
        if tcfg is not None and getattr(tcfg, "pad_token_id", None) is None:
            tcfg.pad_token_id = pad_id
        load_kwargs["config"] = hf_config

    # —— 装载模型 ——
    if kind == "ov15":
        from transformers import AutoModelForCausalLM
        model = _from_pretrained(AutoModelForCausalLM, cfg["model_id"], load_kwargs)
    else:
        from transformers import AutoModelForImageTextToText
        model = _from_pretrained(AutoModelForImageTextToText, cfg["model_id"], load_kwargs)

    # 冻结视觉塔
    for n, p in model.named_parameters():
        if any(v in n.lower() for v in VISION_MARKERS):
            p.requires_grad_(False)

    if cfg["gradient_checkpointing"]:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    if cfg["train_mode"] in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model
        if cfg["train_mode"] == "qlora":
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg["gradient_checkpointing"])

        if kind == "ov":
            target_modules = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|"
                              r"gate_proj|up_proj|down_proj)$")
            modules_to_save = ["multi_modal_projector"]
        else:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]
            modules_to_save = []

        lora_cfg = LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
            bias="none", task_type="CAUSAL_LM",
            target_modules=target_modules, modules_to_save=modules_to_save)
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    elif cfg["train_mode"] == "full":
        for n, p in model.named_parameters():
            p.requires_grad_(not any(v in n.lower() for v in VISION_MARKERS))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[full] trainable params ≈ {n_train/1e9:.2f} B")
    else:
        raise ValueError(f"未知 train_mode: {cfg['train_mode']}")

    return model, processor


# --------------------------------------------------------------------------- #
# 4. 划分 -> 得到 train/val 的 (split_jsonl, image_root) 列表                    #
# --------------------------------------------------------------------------- #
def _resolve_train_sets(cfg):
    """向后兼容：把 cfg["train_sets"] 或旧的单数据集写法规整成 [(jsonl, image_root), ...]。"""
    sets = cfg.get("train_sets")
    if not sets:
        sets = [{"jsonl": cfg["train_jsonl"], "image_root": cfg.get("image_root")}]
    out = []
    for d in sets:
        jsonl = d["jsonl"]
        root = d.get("image_root") or os.path.dirname(os.path.abspath(jsonl))
        out.append({"jsonl": jsonl, "image_root": root})
    return out


def _make_split_sets(cfg):
    """对每个数据集做 8:1:1 划分（持久化），返回 (train_pairs, val_pairs)：
       每个元素是 (splits/<name>/{train|val}.jsonl, image_root)。"""
    raw = _resolve_train_sets(cfg)                 # [{"jsonl","image_root"}, ...]
    sp = cfg.get("split", {}) or {}
    out_dir = sp.get("out_dir", "splits")
    ratios = tuple(sp.get("ratios", [0.8, 0.1, 0.1]))
    seed = sp.get("seed", 0)
    force = sp.get("force", False)

    ds_cfg = datasets_from_train_sets(raw)         # [{"name","instructions_jsonl","dataset_root"}, ...]
    manifest = ensure_splits(ds_cfg, out_dir=out_dir, ratios=ratios, seed=seed, force=force)

    train_pairs, val_pairs = [], []
    for d, dsc in zip(raw, ds_cfg):
        name = dsc["name"]
        root = d["image_root"]
        train_pairs.append((split_file_path(out_dir, name, "train"), root))
        # 仅当 val 非空才加入（小数据集可能 val 为空）
        if len(scene_set(manifest, name, "val")) > 0:
            val_pairs.append((split_file_path(out_dir, name, "val"), root))
    return train_pairs, val_pairs, manifest


# --------------------------------------------------------------------------- #
# 5. TrainingArguments 构造（兼容 eval_strategy / evaluation_strategy 命名）     #
# --------------------------------------------------------------------------- #
def _build_targs(cfg, do_eval):
    base = dict(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"],
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        lr_scheduler_type="cosine",
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        remove_unused_columns=False,
        dataloader_num_workers=cfg["num_workers"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        report_to="none",
        seed=cfg["seed"],
    )
    if do_eval:
        base["per_device_eval_batch_size"] = cfg.get("per_device_eval_batch_size",
                                                     cfg["per_device_batch_size"])
        # 新版用 eval_strategy；旧版用 evaluation_strategy。先试新名，失败回退旧名。
        try:
            return TrainingArguments(eval_strategy=cfg.get("eval_strategy", "epoch"), **base)
        except TypeError:
            return TrainingArguments(evaluation_strategy=cfg.get("eval_strategy", "epoch"), **base)
    return TrainingArguments(**base)


# --------------------------------------------------------------------------- #
# 6. 跑训练                                                                     #
# --------------------------------------------------------------------------- #
def run(cfg):
    if cfg.get("attn_impl") == "":
        cfg["attn_impl"] = None

    model, processor = build_model_and_processor(cfg)

    # —— 8:1:1 划分（持久化）——
    sp = cfg.get("split", {}) or {}
    if sp.get("enabled", True):
        train_pairs, val_pairs, _ = _make_split_sets(cfg)
        if not sp.get("eval_on_val", True):
            val_pairs = []
    else:
        # 关闭划分：退回「全量训练」（不推荐，benchmark 会泄漏）
        raw = _resolve_train_sets(cfg)
        train_pairs = [(d["jsonl"], d["image_root"]) for d in raw]
        val_pairs = []
        print("[warn] split.enabled=False：使用全部数据训练，benchmark 测试集将与训练重叠！")

    train_ds = RFInstructionDataset(train_pairs, processor, cfg["system_prompt"], cfg["model_kind"])
    eval_ds = RFInstructionDataset(val_pairs, processor, cfg["system_prompt"], cfg["model_kind"]) \
        if val_pairs else None
    collator = DataCollatorRFGPT(processor)

    print(f"训练样本数: {len(train_ds)}"
          + (f"  | 验证样本数: {len(eval_ds)}" if eval_ds else "  | 不做验证")
          + f"  | 模型: {cfg['model_id']} ({cfg['model_kind']})")
    print(f"  train splits: {[p for p,_ in train_pairs]}")
    if eval_ds:
        print(f"  val   splits: {[p for p,_ in val_pairs]}")

    targs = _build_targs(cfg, do_eval=(eval_ds is not None))
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=eval_ds, data_collator=collator)
    trainer.train()

    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])
    print(f"完成。权重/适配器已保存到 {cfg['output_dir']}")
    if eval_ds:
        try:
            print("最终验证集指标:", trainer.evaluate())
        except Exception as e:  # noqa
            print(f"[warn] 末次 evaluate 失败（可忽略）：{e}")


# --------------------------------------------------------------------------- #
# 7. 入口（VSCode 点 ▶ Run；参数都在这里改）                                     #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CONFIG = {
        # —— 选模型 ——
        "model_kind": "ov15",
        "model_id":  "./model/LLaVA-OneVision-1.5-4B-Instruct",
        # "model_kind": "ov",
        # "model_id":  "./model/llava-onevision-qwen2-0.5b-ov-hf",

        # —— 数据 / 输出 ——（NR + LTE + WiFi 一起训；图像相对各自 image_root 解析）
        "train_sets": [
            {"jsonl": "dataset_nr/instructions.jsonl",   "image_root": "dataset_nr"},
            {"jsonl": "dataset_lte/instructions.jsonl",  "image_root": "dataset_lte"},
            {"jsonl": "dataset_wifi/instructions.jsonl", "image_root": "dataset_wifi"},
        ],
        "output_dir":     "./model/rfgpt_ov15_lora_4b_nr_lte_wifi",
        "system_prompt":  DEFAULT_SYSTEM_PROMPT,
        "resize":         0,
        "max_pixels":     0,

        # —— 8:1:1 划分（train 训练 / val 验证 / test 留给 benchmark）——
        "split": {
            "enabled":     True,
            "out_dir":     "splits",          # 与 build_benchmark.py 必须一致
            "ratios":      [0.8, 0.1, 0.1],   # train : val : test
            "seed":        0,                 # 与 build_benchmark.py 必须一致
            "force":       False,             # True=忽略已有 manifest 重新划分
            "eval_on_val": True,              # 训练中用 val 算 eval loss
        },
        "eval_strategy":            "epoch",  # "epoch" / "steps"（steps 需另设 eval_steps）
        "per_device_eval_batch_size": 1,

        # —— 训练模式 ——
        "train_mode":   "lora",     # "lora" / "qlora" / "full"
        "lora_r":       16,
        "lora_alpha":   32,
        "lora_dropout": 0.05,

        # —— 超参（对齐论文：lr 2e-4 / 3 epoch / cosine / 5% warmup）——
        "per_device_batch_size": 1,
        "grad_accum":            16,
        "lr":                    2e-4,
        "epochs":                3.0,
        "warmup_ratio":          0.05,
        "weight_decay":          0.0,
        "max_grad_norm":         1.0,

        # —— 工程 ——
        "bf16":                  True,
        "gradient_checkpointing": True,
        "attn_impl":             "sdpa",
        "num_workers":           4,
        "logging_steps":         10,
        "save_steps":            500,
        "save_total_limit":      3,
        "seed":                  0,
    }
    run(CONFIG)

# ============================================================================
# 全量微调(train_mode="full")需多卡 + deepspeed ZeRO-3，命令行启动分布式：
#   accelerate launch --config_file ds_zero3.yaml RFGPT-SFT.py
# LoRA/QLoRA 单卡可直接点 ▶ Run。
#
# 划分是「持久化 + 幂等」的：首次运行写 splits/manifest.json，之后训练与 benchmark 复用同一份，
# 保证 test 集严格隔离。改了数据(指纹变化)或 split.force=True 才会重新划分。
# ============================================================================
