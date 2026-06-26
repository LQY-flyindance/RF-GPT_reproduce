"""
infer_rfgpt.py
=================
训练后抽查：加载 base 模型(+训练好的 LoRA 适配器，或 full 权重)，对一张谱图问一个问题，
打印回答。确认 SFT 后的模型确实在「看」RF 谱图。改成 VSCode 点 ▶ 直接运行（参数在底部 CONFIG）。

两个家族都支持（和 rfgpt_sft.py 对应）：
  model_kind="ov"   —— 原版 LLaVA-OneVision（AutoModelForImageTextToText）
  model_kind="ov15" —— 最新 1.5（AutoModelForCausalLM + trust_remote_code + qwen_vl_utils）
"""

import torch
from PIL import Image
from transformers import AutoProcessor

DEFAULT_SYSTEM_PROMPT = (
    "You are an RF expert. You are shown a spectrogram of a wideband radio-frequency "
    "recording where the horizontal axis is time and the vertical axis is frequency. "
    "Answer the question about the signal concisely and accurately."
)


def load(cfg):
    kind = cfg["model_kind"]
    trust = (kind == "ov15")
    # processor 优先从适配器目录取（训练时一并存了）；没有就从 base 取
    proc_src = cfg.get("adapter") or cfg["base"]
    processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=trust)
    processor.tokenizer.padding_side = "left"   # 生成用左 padding

    load_kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if trust:
        load_kwargs["trust_remote_code"] = True
        from transformers import AutoModelForCausalLM as Cls
    else:
        from transformers import AutoModelForImageTextToText as Cls
    model = Cls.from_pretrained(cfg["base"], **load_kwargs)

    if cfg.get("adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg["adapter"])
    model.eval()
    return model, processor


def build_inputs(cfg, processor):
    kind = cfg["model_kind"]
    if kind == "ov15":
        img_item = {"type": "image", "image": cfg["image"]}
    else:
        img_item = {"type": "image"}
    convo = []
    if cfg["system_prompt"]:
        convo.append({"role": "system",
                      "content": [{"type": "text", "text": cfg["system_prompt"]}]})
    convo.append({"role": "user",
                  "content": [img_item, {"type": "text", "text": cfg["question"]}]})

    text = processor.apply_chat_template(convo, add_generation_prompt=True, tokenize=False)
    if kind == "ov15":
        from qwen_vl_utils import process_vision_info
        images, _ = process_vision_info(convo)
    else:
        images = [Image.open(cfg["image"]).convert("RGB")]
    return processor(text=[text], images=images, return_tensors="pt")


def run(cfg):
    model, processor = load(cfg)
    inputs = build_inputs(cfg, processor)
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]   # 只解码新生成部分
    print("Q:", cfg["question"])
    print("A:", processor.decode(gen, skip_special_tokens=True).strip())


if __name__ == "__main__":
    # ===================== 配置：改完直接点 ▶ Run =====================
    CONFIG = {
        "model_kind":  "ov",     # 要和训练时一致："ov" / "ov15"
        "base":        "llava-hf/llava-onevision-qwen2-7b-ov-hf",  # base 模型 id；full 微调则填训练输出目录
        "adapter":     "runs/rfgpt_ov7b_lora",   # LoRA 适配器目录；full 微调时设为 None
        "image":       "dataset_nr/spec/nr_000000.png",
        "question":    "How many distinct UEs are present? Answer with a single integer.",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "max_new_tokens": 256,
    }
    # ================================================================
    run(CONFIG)
