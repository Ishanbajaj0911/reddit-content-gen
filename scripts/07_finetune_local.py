"""LoRA fine-tune on the laptop GPU (6 GB) with a SMALL base model, plain Hugging Face stack.

Purpose: prove the full pipeline end to end locally (train -> merge -> GGUF -> Ollama) before
spending Kaggle GPU hours on the 4B model in scripts/04_finetune_unsloth.py.

Defaults are sized for an RTX 4050 6 GB: Qwen2.5-0.5B-Instruct in bf16, LoRA r=16, seq 512,
batch 8 x grad-accum 2, a 6,000-example subset, 1 epoch (about 10-15 minutes).

Usage:
  uv run python scripts/07_finetune_local.py --base models/Qwen2.5-0.5B-Instruct --max-train 6000          # pipeline check
  uv run python scripts/07_finetune_local.py --base models/Qwen2.5-1.5B-Instruct --load-4bit --per-sub 650 --bs 4 --accum 4   # QLoRA, best on 6 GB
"""
import argparse, json, pathlib, random, time
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/sft/train.jsonl")
    ap.add_argument("--val", default="data/sft/val.jsonl")
    ap.add_argument("--out", default="outputs/local_lora")
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--max-val", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA: load the base in 4-bit NF4 (bitsandbytes)")
    ap.add_argument("--per-sub", type=int, default=0, help="if >0, balanced subset: this many train examples per subreddit")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not visible to torch"
    dev = torch.cuda.get_device_name(0)
    print(f"GPU: {dev}, VRAM {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files={"train": args.train, "val": args.val})
    ds["train"] = ds["train"].shuffle(seed=42)
    if args.per_sub > 0:
        import collections
        seen, keep = collections.Counter(), []
        for i, sub in enumerate(ds["train"]["subreddit"]):
            if seen[sub] < args.per_sub:
                seen[sub] += 1; keep.append(i)
        ds["train"] = ds["train"].select(keep)
    else:
        ds["train"] = ds["train"].select(range(min(args.max_train, len(ds["train"]))))
    ds["val"] = ds["val"].select(range(min(args.max_val, len(ds["val"]))))

    def encode(ex):
        """Tokenize the chat; mask everything before the assistant turn so loss is on the comment only."""
        msgs = ex["messages"]
        prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = list(tok(prompt_txt, add_special_tokens=False)["input_ids"])
        full_ids = list(tok(full_txt, add_special_tokens=False)["input_ids"])[: args.max_len]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

    cols = ds["train"].column_names
    ds = ds.map(encode, remove_columns=cols)   # no num_proc: Windows spawn re-imports this script

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bs, per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=12, weight_decay=0.01, bf16=True,
        logging_steps=20, eval_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=200, save_total_limit=1,
        report_to="none", seed=42, dataloader_pin_memory=False)
    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

    t0 = time.time()
    before = trainer.evaluate()
    print("eval loss BEFORE training:", round(before["eval_loss"], 4))
    trainer.train()
    after = trainer.evaluate()
    print("eval loss AFTER training:", round(after["eval_loss"], 4), f"({(time.time()-t0)/60:.1f} min)")

    # merge LoRA into the base weights and save a plain HF checkpoint for GGUF conversion
    merged_dir = pathlib.Path(args.out) / "merged"
    adapter_dir = pathlib.Path(args.out) / "adapter"
    model.save_pretrained(adapter_dir); tok.save_pretrained(adapter_dir)
    print("LoRA adapter saved to", adapter_dir)
    if args.load_4bit:
        # cannot merge into 4-bit weights: free the GPU, reload the base in bf16 on CPU, attach adapter, merge
        from peft import PeftModel
        del model, trainer; torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": "cpu"})
        model = PeftModel.from_pretrained(base, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    json.dump({"base": args.base, "train_examples": len(ds["train"]), "eval_loss_before": before["eval_loss"],
               "eval_loss_after": after["eval_loss"], "gpu": dev}, open(pathlib.Path(args.out) / "run.json", "w"), indent=2)
    print("merged model saved to", merged_dir)


if __name__ == "__main__":
    main()
