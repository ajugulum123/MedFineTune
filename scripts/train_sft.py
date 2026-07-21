#!/usr/bin/env python3
"""QLoRA SFT of Qwen2.5-7B-Instruct as a medical knowledge assistant.

Reads the curated chat data (DataMed/training/train.jsonl + val.jsonl, produced
by prep_training.py) and fine-tunes a LoRA adapter with 4-bit quantization so it
fits on a single 24 GB GPU (Lambda A10) or larger.

The dataset is in "conversational" format ({"messages":[...]}), which TRL's
SFTTrainer detects and renders with the model's own chat template -- no template
is hard-coded here.

Typical run on a Lambda instance:
    python3 scripts/train_sft.py \
        --hub-model-id <your-hf-username>/qwen2.5-7b-med-assistant --push

Outputs the LoRA adapter to --output-dir (default DataMed/training/adapter/),
and, with --push, also to the Hugging Face Hub. Merge/convert to GGUF later for
local inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "DataMed" / "training"

# Qwen2.5 attention + MLP projection modules -- standard LoRA targets.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DATA_DIR / "adapter")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-length", type=int, default=2048)   # holds p99; see token_report
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)      # effective batch = 16
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--no-4bit", action="store_true", help="Full-precision LoRA (needs ~40GB).")
    p.add_argument("--hub-model-id", default=None, help="e.g. username/qwen2.5-7b-med-assistant")
    p.add_argument("--push", action="store_true", help="Push adapter to the HF Hub.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    train_f = args.data_dir / "train.jsonl"
    val_f = args.data_dir / "val.jsonl"
    if not train_f.exists():
        raise SystemExit(f"Missing {train_f}. Run prep_training.py first.")

    ds = load_dataset("json", data_files={
        "train": str(train_f), "validation": str(val_f)})

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Render conversational examples ({"messages": [...]}) into a single "text"
    # field with the model's chat template. TRL 0.12.2's packing path expects a
    # plain text field, so we materialize it here rather than relying on
    # auto-detection.
    def _render(example: dict) -> dict:
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"], tokenize=False
            )
        }

    ds = ds.map(_render, remove_columns=["messages"])

    quant = None
    if not args.no_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # required with gradient checkpointing

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )

    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        # Default eval batch is 8; at 2048 tokens x 152k vocab the fp32 eval
        # logits alone are ~9 GiB, which OOMs a 40 GB card.
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_seq_length=args.max_length,
        dataset_text_field="text",          # rendered from messages above
        packing=True,                       # pack short table examples for efficiency
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        push_to_hub=args.push,
        hub_model_id=args.hub_model_id,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()

    trainer.save_model(str(args.output_dir))     # LoRA adapter + config
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"\nAdapter saved to {args.output_dir}")

    if args.push and args.hub_model_id:
        trainer.push_to_hub()
        print(f"Pushed adapter to https://huggingface.co/{args.hub_model_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
