"""
rfgpt_sft.py
=================
RF-GPT 复现 —— 第四步：把一个 LLaVA 式多模态 LLM 在 RF 合成指令数据上做领域 SFT。
本版改动：① 支持两个 LLaVA 家族、可选「大/小」模型；② 改成 VSCode 点 ▶ 直接运行
（参数都在文件底部的 CONFIG，不用命令行）；③ 支持 NR + LTE 多数据集一起混训。

★ 多数据集混训怎么做的（最小改动）★
  训练只用到每条样本的 image / instruction / answer 三个字段；task_type（NR 的 nrie_* 与
  LTE 的 lrie_* 不同）不参与训练，所以两套数据可直接混。唯一要处理的是：两边图像路径都是
  spec/xxx.png 这种相对路径，要各自相对自己的数据集根目录解析。做法：读入时给每条样本打上
  _image_root 标记，__getitem__ 用它来拼绝对路径。HF Trainer 训练默认 shuffle，NR/LTE 会
  自动交错，无需手动打散。

论文要点（已逐条落实）：
  * RF-GPT 不是新架构、也不是从零预训练，就是「视觉编码器 + 适配器 + 解码器 LLM」这套
    LLaVA 结构，在 RF 谱图指令数据上做 SFT。
  * 谱图当普通图像喂给视觉编码器（spectrogram.py / spectrogram_lte.py 产出的 512x512 PNG）。
  * 监督只加在 answer token 上（collator 里把 prompt 段 label 置 -100）。
  * 损失 = 标准 autoregressive cross-entropy，模型在传入 labels 时自动算。

================== 选哪个模型（10B 以内，一大一小，二选一族）==================
A) model_kind="ov"   —— 原版 LLaVA-OneVision（HF transformers 原生支持，本脚本按此族编写/验证结构）
     大: llava-hf/llava-onevision-qwen2-7b-ov-hf     (~8B)   ← 默认
     小: llava-hf/llava-onevision-qwen2-0.5b-ov-hf   (0.5B)
     下载: huggingface-cli download llava-hf/llava-onevision-qwen2-7b-ov-hf --local-dir ./ckpt/ov-7b
           huggingface-cli download llava-hf/llava-onevision-qwen2-0.5b-ov-hf --local-dir ./ckpt/ov-0.5b
     依赖: transformers>=4.49, peft, accelerate, pillow, (qlora 时 bitsandbytes)

B) model_kind="ov15" —— 最新 LLaVA-OneVision-1.5（更强，Qwen2.5-VL 式，需 trust_remote_code + qwen_vl_utils）
     大: lmms-lab/LLaVA-OneVision-1.5-8B-Instruct     (~9B)
     小: lmms-lab/LLaVA-OneVision-1.5-4B-Instruct     (~4B)
     下载: huggingface-cli download lmms-lab/LLaVA-OneVision-1.5-8B-Instruct --local-dir ./ckpt/ov15-8b
           huggingface-cli download lmms-lab/LLaVA-OneVision-1.5-4B-Instruct --local-dir ./ckpt/ov15-4b
     额外依赖: pip install qwen-vl-utils   （1.5 用它从 messages 抽图）
     ⚠ 1.5 走自定义远程代码，本脚本按其官方 model card 的用法接了进来，但我无法在本机实跑验证；
       第一次跑若在 collator / 加载处报错，把报错贴回来即可。要绝对稳就先用 A。

（注：下载需要先 `pip install -U huggingface_hub`；私有/受限模型要先 `huggingface-cli login`。
  下载完可把 model_id 直接填本地目录，如 "./ckpt/ov-7b"，省得每次连 HF。）

这份脚本未在本机实跑（容器无 GPU/网络/权重）。请在你的 H200 上跑。
"""

import os
import json

import torch
from torch.utils.data import Dataset
from PIL import Image

from transformers import AutoProcessor, Trainer, TrainingArguments


DEFAULT_SYSTEM_PROMPT = (
    "You are an RF expert. You are shown a spectrogram of a wideband radio-frequency "
    "recording where the horizontal axis is time and the vertical axis is frequency. "
    "Answer the question about the signal concisely and accurately."
)

# 视觉子模块名（用于冻结视觉塔 / 跨家族通用）
VISION_MARKERS = ("vision_tower", "vision_model", "visual", "vit", "image_encoder")


# --------------------------------------------------------------------------- #
# 1. 数据集：每行一条 (image, instruction, answer)                              #
#    __getitem__ 只产出 渲染好的 prompt/full 文本 + 该样本的图像对象列表；         #
#    真正 tokenize/图像预处理在 collator 整批做。                                 #
#                                                                              #
#    ★ 多数据集：__init__ 收 [(jsonl_path, image_root), ...]，把 NR 与 LTE 的     #
#      样本读进同一个列表，并给每条样本打上 _image_root 标记，使各自的             #
#      spec/nr_*.png 与 spec/lte_*.png 相对各自数据集根目录解析。                 #
# --------------------------------------------------------------------------- #
class RFInstructionDataset(Dataset):
    def __init__(self, train_sets, processor, system_prompt, model_kind):
        # train_sets: [(jsonl_path, image_root), ...]  支持多个数据集（NR + LTE 一起训）
        self.records = []
        for jsonl_path, image_root in train_sets:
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
        # ov15(Qwen 式)需要在 message 里带上图像路径，供 qwen_vl_utils 抽取；
        # ov 原版模板只认 {"type":"image"} 占位符，PIL 另外传给 processor。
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
        # 用每条样本自己的 _image_root 解析相对路径（NR / LTE 各相对各自根目录）
        image_root = rec.get("_image_root", "")
        img_path = img_rel if os.path.isabs(img_rel) else os.path.join(image_root, img_rel)

        prompt_convo, full_convo = self._conversations(img_path, rec["instruction"], rec["answer"])
        prompt_text = self.processor.apply_chat_template(
            prompt_convo, add_generation_prompt=True, tokenize=False)
        full_text = self.processor.apply_chat_template(
            full_convo, add_generation_prompt=False, tokenize=False)

        if self.model_kind == "ov15":
            from qwen_vl_utils import process_vision_info   # 延迟导入：仅 ov15 需要
            image_inputs, _ = process_vision_info(full_convo)   # 读路径+按 min/max pixels 预缩放
            images = image_inputs                                # list[PIL]
        else:
            images = [Image.open(img_path).convert("RGB")]       # list[PIL]

        return {"prompt_text": prompt_text, "full_text": full_text, "images": images}


# --------------------------------------------------------------------------- #
# 2. Collator（两族通用）：整批 tokenize+预处理，并把 prompt 段 label 屏蔽成 -100  #
# --------------------------------------------------------------------------- #
class DataCollatorRFGPT:
    """loss 只加在 answer 上：
      1) processor 对整批 full_text+images 预处理（右 padding，真实 token 左对齐）。
      2) 每条样本单独跑一次 processor(prompt_text, 该样本图) 拿展开后的 prompt 长度 plen_i
         -> labels[i, :plen_i] = -100（answer 起点之前全屏蔽，含图像 token）。
      3) padding 位也置 -100。
    两族唯一差别在「图像从哪来」：ov 直接传 PIL；ov15 传 qwen_vl_utils 抽好的图。collator 不关心，
    统一把每条样本的 images 展平喂给 processor。"""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        images = [im for f in features for im in f["images"]]   # 展平：每图 1 个占位符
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
    """加载；若因 attn_implementation 不被该自定义模型接受而报错，去掉它重试。"""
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

    processor = AutoProcessor.from_pretrained(cfg["model_id"], trust_remote_code=trust)
    processor.tokenizer.padding_side = "right"   # 训练右 padding（推理才左 padding）
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # 控制图像 token 数（省显存/更接近论文固定 token 数）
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

    # 加载模型：ov 用 AutoModelForImageTextToText（HF 原生 VLM 通用类）；
    #           ov15 用 AutoModelForCausalLM + trust_remote_code（官方 card 的用法）。
    if kind == "ov15":
        from transformers import AutoModelForCausalLM
        model = _from_pretrained(AutoModelForCausalLM, cfg["model_id"], load_kwargs)
    else:
        from transformers import AutoModelForImageTextToText
        model = _from_pretrained(AutoModelForImageTextToText, cfg["model_id"], load_kwargs)

    # 冻结视觉塔（按名字匹配，跨家族通用）
    for n, p in model.named_parameters():
        if any(v in n.lower() for v in VISION_MARKERS):
            p.requires_grad_(False)

    if cfg["gradient_checkpointing"]:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()   # 冻结基座+梯度检查点时，确保梯度回流到 LoRA

    if cfg["train_mode"] in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model
        if cfg["train_mode"] == "qlora":
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg["gradient_checkpointing"])

        if kind == "ov":
            # 已知子模块名：用 regex 把 LoRA 限定在 language_model，projector 全量训练并保存
            target_modules = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|"
                              r"gate_proj|up_proj|down_proj)$")
            modules_to_save = ["multi_modal_projector"]
        else:
            # ov15 子模块命名未知：按线性层名匹配（可能含视觉层的 LoRA，无害），不强制保存某个 projector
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
        # 全量微调：解冻除视觉塔外的所有参数（需 deepspeed ZeRO-3 / FSDP，单卡放不下）
        for n, p in model.named_parameters():
            p.requires_grad_(not any(v in n.lower() for v in VISION_MARKERS))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[full] trainable params ≈ {n_train/1e9:.2f} B")
    else:
        raise ValueError(f"未知 train_mode: {cfg['train_mode']}")

    return model, processor


# --------------------------------------------------------------------------- #
# 4. 把 CONFIG 规整成数据集列表（支持多数据集 + 向后兼容单数据集）               #
# --------------------------------------------------------------------------- #
def _resolve_train_sets(cfg):
    """返回 [(jsonl_path, image_root), ...]。
    新（多数据集，NR+LTE 一起训）：
        cfg["train_sets"] = [{"jsonl": ..., "image_root": ...}, ...]
    旧（单数据集，向后兼容）：cfg["train_jsonl"] + cfg["image_root"]
    image_root 省略时默认取对应 jsonl 所在目录。"""
    sets = cfg.get("train_sets")
    if not sets:   # 向后兼容单数据集写法
        sets = [{"jsonl": cfg["train_jsonl"], "image_root": cfg.get("image_root")}]
    out = []
    for d in sets:
        jsonl = d["jsonl"]
        root = d.get("image_root") or os.path.dirname(os.path.abspath(jsonl))
        out.append((jsonl, root))
    return out


# --------------------------------------------------------------------------- #
# 5. 跑训练                                                                     #
# --------------------------------------------------------------------------- #
def run(cfg):
    if cfg.get("attn_impl") == "":
        cfg["attn_impl"] = None

    model, processor = build_model_and_processor(cfg)

    train_sets = _resolve_train_sets(cfg)
    train_ds = RFInstructionDataset(
        train_sets, processor, cfg["system_prompt"], cfg["model_kind"])
    collator = DataCollatorRFGPT(processor)
    roots = [r for _, r in train_sets]
    print(f"训练样本数: {len(train_ds)}  | 数据集: {roots}  | 模型: {cfg['model_id']} ({cfg['model_kind']})")
    # 注：Trainer 训练默认 shuffle，NR/LTE 会自动交错混合，无需手动打散。

    targs = TrainingArguments(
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
        remove_unused_columns=False,   # 自定义 collator 收 dataset 原始 dict，必须关
        dataloader_num_workers=cfg["num_workers"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        report_to="none",
        seed=cfg["seed"],
    )

    trainer = Trainer(model=model, args=targs,
                      train_dataset=train_ds, data_collator=collator)
    trainer.train()

    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])
    print(f"完成。权重/适配器已保存到 {cfg['output_dir']}")


# --------------------------------------------------------------------------- #
# 6. 入口（VSCode 点 ▶ Run；参数都在这里改）                                     #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # ===================== 配置：改完直接点 ▶ Run =====================
    CONFIG = {
        # —— 选模型 —— (二选一族；大/小见文件顶部说明)
        # "model_kind": "ov15",      # "ov"=原版OneVision(稳,默认) / "ov15"=最新1.5(需trust_remote_code+qwen_vl_utils)
        # "model_id":  "./model/LLaVA-OneVision-1.5-4B-Instruct",
        "model_kind": "ov",
        "model_id":"./model/llava-onevision-qwen2-0.5b-ov-hf",


        # —— 数据 / 输出 ——（NR + LTE + umts一起训；各数据集图像相对各自 image_root 解析）
        "train_sets": [
            {"jsonl": "dataset_nr/instructions.jsonl",  "image_root": "dataset_nr"},
            {"jsonl": "dataset_lte/instructions.jsonl", "image_root": "dataset_lte"},
            {"jsonl": "dataset_wifi/instructions.jsonl", "image_root": "dataset_wifi"},
        ],
        # 旧的单数据集写法仍兼容（设了 train_sets 就优先用它，下面两行会被忽略）：
        # "train_jsonl":  "dataset_nr/instructions.jsonl",
        # "image_root":   "dataset_nr",
        "output_dir":     "./model/rfgpt_ov_full_0.5b_nr_lte_umts",   
        "system_prompt":  DEFAULT_SYSTEM_PROMPT,
        "resize":         0,        # 仅 ov：>0 把谱图 resize 成 NxN 压低图像 token（如 384）
        "max_pixels":     0,        # 仅 ov15：>0 限制每图最大像素控制 token（如 200704=448²）

        # —— 训练模式 ——
        "train_mode":   "full",     # "lora" / "qlora"(4bit省显存) / "full"(最贴论文,需多卡 deepspeed)
        "lora_r":       16,
        "lora_alpha":   32,
        "lora_dropout": 0.05,

        # —— 超参（默认对齐论文：lr 2e-4 / 3 epoch / cosine / 5% warmup）——
        "per_device_batch_size": 1,
        "grad_accum":            16,    # 8卡×1×32=全局256(对齐论文)；单卡可调大这个数
        "lr":                    2e-4,
        "epochs":                3.0,
        "warmup_ratio":          0.05,
        "weight_decay":          0.0,
        "max_grad_norm":         1.0,

        # —— 工程 ——
        "bf16":                  True,
        "gradient_checkpointing": True,
        "attn_impl":             "sdpa",   # "sdpa" / "flash_attention_2"(装了flash-attn) / ""=默认
        "num_workers":           4,        # 遇 processor 序列化报错改 0
        "logging_steps":         10,
        "save_steps":            500,
        "save_total_limit":      3,
        "seed":                  0,
    }
    # ================================================================
    run(CONFIG)


# ============================================================================
# 附：全量微调（train_mode="full"）需多卡 + deepspeed ZeRO-3。点 Run 跑不了全量，
#     得用命令行启动分布式（这一步绕不开命令行）：
#   1) accelerate config  生成 ds_zero3.yaml（distributed_type: DEEPSPEED, zero_stage: 3,
#      mixed_precision: bf16, num_processes: 8, gradient_accumulation_steps: 32）
#   2) 把上面 CONFIG 里 "train_mode" 改 "full"，然后：
#      accelerate launch --config_file ds_zero3.yaml rfgpt_sft.py
#      （CONFIG 已写死，accelerate 只负责把它分布到 8 卡）
# LoRA/QLoRA 单卡或多卡都能直接点 ▶ Run（多卡想并行再用 accelerate launch 包一下即可）。
# ============================================================================