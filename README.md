# Omni-Core-Agent

![Base Model](https://img.shields.io/badge/Base%20Model-Qwen%2FQwen3.5--9B-blue)
![Method](https://img.shields.io/badge/Method-QLoRA%20(4--bit%20NF4)-green)
![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Transformers%20%7C%20TRL%20%7C%20PEFT-orange)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-yagyu77%2FOmni--Core--Agent-yellow)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)

**Omni-Core-Agent** is a fine-tuned STEM, software engineering, and structured-reasoning LoRA adapter built on top of **[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)**.

Trained via QLoRA Supervised Fine-Tuning (SFT) on a 15,493-sample high-density reasoning curriculum (incorporating Fable and DeepSeek-derived trajectories), this project focuses on maximizing multi-step logical deduction, algorithmic accuracy, and strict instruction-following across Japanese and English within consumer/cloud GPU memory constraints.

---

## Key Features

- **Frontier Reasoning Distillation:** Trained on 15,493 curated STEM, coding, and agentic planning samples with sequence packing (`packing=True`) for high token efficiency.
- **Memory-Efficient QLoRA Pipeline:** 4-bit NF4 quantization with double quantization and FP16 compute (`paged_adamw_8bit`), runnable on dual T4 (Kaggle) or single T4/L4/A100 (Google Colab) GPUs.
- **Bilingual Technical Fluency:** Handles complex architectural explanations, mathematical derivations, and production-ready code generation in both Japanese (`ja`) and English (`en`).
- **Resumable Checkpoint Architecture:** Seamlessly checkpoints LoRA weights directly to Hugging Face Hub (`yagyu77/Omni-Core-Agent`) for multi-session training across 12-hour compute limits.

---

## Training Progress & Benchmarks

The full dataset (`15,493` shuffled samples, `seed=42`) is trained in staged checkpoints:

| Milestone | Dataset Coverage | Tokens Processed | Training Loss | Token Accuracy | Gradient Norm | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 180** | 30.9% (~4,787 items) | ~11.76M | `1.331` | `71.09%` | `9.812` | Completed |
| **`checkpoint-200`** | **34.3% (~5,314 items)** | **~13.10M** | **~1.31** | **~71.5%** | **Stable** | **Saved on HF Hub** |
| **Part 2 (Final)** | 100.0% (15,493 items) | ~38.0M | — | — | — | Scheduled |

---

## Repository Structure

```text
Omni-Core-Agent/
├── train.py               # Initial QLoRA SFT training script (DDP / multi-GPU)
├── train_part2.py         # Resumable training script for remaining untrained split (5300..15493)
├── inference.py           # 4-bit inference & streaming test runner
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Installation

```bash
pip install -U torch transformers accelerate peft trl bitsandbytes datasets huggingface_hub "pyarrow<24"
```

---

## Quickstart: Inference

Load `Qwen/Qwen3.5-9B` in 4-bit precision and attach the `checkpoint-200` adapter from Hugging Face:

```python
import os
import torch
from huggingface_hub import login, snapshot_download
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)

# Authenticate with Hugging Face (required if repo is private)
login(token=os.environ.get("HF_TOKEN"))

MODEL_ID = "Qwen/Qwen3.5-9B"
HF_REPO_ID = "yagyu77/Omni-Core-Agent"
CHECKPOINT = "checkpoint-200"

# 1. Download LoRA adapter weights
ckpt_dir = snapshot_download(repo_id=HF_REPO_ID, allow_patterns=[f"{CHECKPOINT}/*"])
adapter_path = os.path.join(ckpt_dir, CHECKPOINT)

# 2. Load tokenizer & 4-bit quantized base model
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

config = AutoConfig.from_pretrained(MODEL_ID)
config.torch_dtype = torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    dtype=torch.float16,
    device_map="auto",
    attn_implementation="sdpa",
)

# 3. Load LoRA adapter
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# 4. Run streaming inference
def generate_response(prompt: str, max_new_tokens: int = 1024, temperature: float = 0.6):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    with torch.no_grad():
        model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

if __name__ == "__main__":
    generate_response(
        "Pythonで非同期処理（asyncio）を使い、最大同時実行数を3に制限しながら10個のURLからデータを取得する実用的なコードを書いてください。"
    )
```

---

## Roadmap

- [x] Curate and shuffle 15,493-item STEM & coding dataset (`seed=42`)
- [x] Configure multi-GPU FP16 QLoRA pipeline with Hugging Face checkpointing
- [x] Complete Phase 1 training (`checkpoint-200`, ~34.3% dataset coverage)
- [ ] Run inference benchmarks against base `Qwen/Qwen3.5-9B`
- [ ] Complete Phase 2 training (`train_part2.py`) to achieve 100% dataset coverage
- [ ] Merge LoRA weights and export GGUF / AWQ quantizations for local deployment

---

## License & Acknowledgments

- **Base Model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) by Alibaba Cloud.
- **Adapter Weights & Training Code:** Released under the Apache 2.0 License (subject to upstream Qwen model license terms).
