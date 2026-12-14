"""Convert {"messages": [system, user, assistant]} to TRL prompt-completion format.

    uv run python convert.py

With {"prompt": [...], "completion": [...]}, SFTTrainer computes loss only on the
completion (the answer), not on the system prompt or the retrieved regulation text.
"""

import json

PAIRS = [
    ("data/train/train.jsonl", "data/train/train_pc.jsonl"),
    ("data/eval/eval.jsonl", "data/eval/eval_pc.jsonl"),
]


def convert(row: dict) -> dict:
    msgs = row["messages"]
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant"], f"unexpected roles: {roles}"
    return {"prompt": msgs[:2], "completion": msgs[2:]}


def main():
    for src, dst in PAIRS:
        with open(src) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        with open(dst, "w") as f:
            for row in rows:
                f.write(json.dumps(convert(row), ensure_ascii=False) + "\n")
        print(f"{src} -> {dst}: {len(rows)} examples")


if __name__ == "__main__":
    main()
