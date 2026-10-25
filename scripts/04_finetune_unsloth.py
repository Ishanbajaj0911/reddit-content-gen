"""QLoRA fine-tune on the SFT jsonl with Unsloth, then export GGUF for Ollama.

Run this on a Kaggle notebook (T4 16GB, free) or Colab, NOT on the 6GB laptop GPU
(the laptop could only handle a ~1B model with tiny batches). Upload data/sft/*.jsonl as a
Kaggle dataset, or regenerate them inside the notebook from the attached Kaggle dataset.

pip install -U unsloth trl datasets
"""
import os, torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

BASE = os.environ.get("BASE_MODEL", "unsloth/Qwen3.5-4B")   # alt: unsloth/gemma-3-4b-it, unsloth/Llama-3.2-3B-Instruct
MAX_LEN = 1024
TRAIN, VAL = "data/sft/train.jsonl", "data/sft/val.jsonl"

model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

ds = load_dataset("json", data_files={"train": TRAIN, "val": VAL})
def fmt(batch):
    return {"text": [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in batch["messages"]]}
ds = ds.map(fmt, batched=True, remove_columns=ds["train"].column_names)

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["val"],
    args=SFTConfig(
        output_dir="outputs/lora", dataset_text_field="text", max_seq_length=MAX_LEN,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,      # effective batch 16
        num_train_epochs=1, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=25, eval_strategy="steps", eval_steps=250, save_steps=500,
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit", weight_decay=0.01, seed=42, report_to="none"))
# learn only from the assistant turn (Qwen/ChatML markers; change for Gemma/Llama templates)
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
trainer.train()
print(trainer.evaluate())

model.save_pretrained("outputs/lora_adapter"); tok.save_pretrained("outputs/lora_adapter")
model.save_pretrained_gguf("outputs/gguf", tok, quantization_method="q4_k_m")   # ~2.5GB for a 4B model
print("GGUF written to outputs/gguf -> download it and run scripts/05_import_ollama.ps1")
