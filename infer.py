"""Generate answers for every eval example, with the base model or base + LoRA adapter.

    uv run --group train python infer.py                            # -> outputs/eval_base.jsonl
    uv run --group train python infer.py --adapter outputs/adapter  # -> outputs/eval_finetuned.jsonl

Greedy decoding, prompt only (system + user); the reference answer is saved alongside.
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

QUESTION_MARKER = "\n\nQuestion: "  # see prompts.build_user_message


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter, e.g. outputs/adapter")
    ap.add_argument("--eval-file", default="data/eval/eval_pc.jsonl")
    ap.add_argument("--meta-file", default="data/eval/eval_meta.jsonl",
                    help="optional; adds source citation and answerable/unanswerable type")
    ap.add_argument("--output", default=None,
                    help="default: outputs/eval_finetuned.jsonl with --adapter, else outputs/eval_base.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    args = ap.parse_args(argv)
    if args.output is None:
        args.output = "outputs/eval_finetuned.jsonl" if args.adapter else "outputs/eval_base.jsonl"
    return args


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    args = parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0}
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = load(args.eval_file)
    meta = load(args.meta_file) if args.meta_file and os.path.exists(args.meta_file) else [{}] * len(rows)
    if args.limit:
        rows = rows[: args.limit]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as out:
        for i, (row, m) in enumerate(zip(rows, meta), 1):
            input_ids = tokenizer.apply_chat_template(
                row["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True
            )["input_ids"].to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    input_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            answer = tokenizer.decode(gen[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            user = row["prompt"][-1]["content"]
            result = {
                "index": i,
                "question": user.rsplit(QUESTION_MARKER, 1)[-1],
                "type": m.get("type"),
                "source_citation": m.get("citation"),
                "generated": answer,
                "reference": row["completion"][-1]["content"],
                "prompt_tokens": input_ids.shape[1],
                "generated_tokens": int(gen.shape[1] - input_ids.shape[1]),
            }
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(rows)}] {result['generated_tokens']} tokens  {result['question'][:70]}")

    print(f"Saved {len(rows)} results to {args.output}")


if __name__ == "__main__":
    main()
