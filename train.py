"""QLoRA fine-tuning of Qwen3-4B-Instruct-2507 on the CFR RAG dataset (needs a CUDA GPU).

    uv run --group train python train.py
    uv run --group train python train.py --epochs 1 --lr 1e-4   # flags override defaults

Loss is computed on the assistant answer only (prompt-completion data +
completion_only_loss=True). check_labels() prints proof of that before training starts.
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--train-file", default="data/train/train_pc.jsonl")
    ap.add_argument("--eval-file", default="data/eval/eval_pc.jsonl")
    ap.add_argument("--output-dir", default="outputs/adapter", help="where the final LoRA adapter is saved")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=8192)
    return ap.parse_args(argv)


def load_model(model_id: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    return model


def check_labels(trainer: SFTTrainer, tokenizer) -> None:
    """Show that only the answer tokens carry loss in the first training batch."""
    batch = next(iter(trainer.get_train_dataloader()))
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    trained = labels != -100
    n_total = int((batch["attention_mask"][0] == 1).sum())
    n_trained = int(trained.sum())
    print("=" * 80)
    print(f"Label check: {n_trained} of {n_total} tokens carry loss "
          f"({100 * n_trained / n_total:.1f}%).")
    print("Text that gets loss:\n" + tokenizer.decode(ids[trained]))
    print("=" * 80)
    if n_trained == 0 or n_trained > 0.5 * n_total:
        raise SystemExit("Completion-only loss is NOT active; refusing to train.")


LORA = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)


def build_config(args) -> SFTConfig:
    return SFTConfig(
        output_dir="outputs/checkpoints",
        max_length=args.max_length,
        completion_only_loss=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # float < 1 = ratio of total steps (transformers 5 dropped warmup_ratio)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",  # we save only the final adapter below
        report_to="none",
    )


def main(argv=None):
    args = parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = load_dataset("json", data_files={"train": args.train_file, "eval": args.eval_file})

    trainer = SFTTrainer(
        model=load_model(args.model),
        args=build_config(args),
        train_dataset=data["train"],
        eval_dataset=data["eval"],
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.model.print_trainable_parameters()
    check_labels(trainer, tokenizer)

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
