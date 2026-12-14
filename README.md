# smallrag: an eCFR RAG dataset for QLoRA fine-tuning

A small learning project that turns the eCFR XML (Titles 1–50) into chat-format training
examples: a question, 5 retrieved CFR sections, and an answer that cites every claim.

| File | What it does |
|---|---|
| `parse.py` | Step 2: streams `data/raw/title-*.xml` into section-level chunks (`data/processed/chunks.jsonl`) |
| `retrieve.py` | Step 3: BM25 index (bm25s) over heading + text; `retrieve(question, k=5)` |
| `prompts.py` | `SYSTEM_PROMPT`, the refusal sentence, and the user-message format. **Use the same module at inference.** |
| `generate.py` | Step 4: generates train/eval examples with `claude-sonnet-5-5` |
| `check_lengths.py` | Step 5: token length stats under the Qwen3 chat template (picked `max_length=8192`) |
| `convert.py` | Step 6: `messages` → `prompt`/`completion` files (`*_pc.jsonl`) for answer-only loss |
| `train.py` | Step 7: QLoRA fine-tuning (GPU) → `outputs/adapter` |
| `infer.py` | Step 7: greedy answers for the eval set, base or base + adapter |
| `setup.sh` | Step 7: GPU box setup: uv, dependencies, CUDA check |
| `tests/test_citations.py` | Tests for the citation check (e.g. `26 CFR 1.167(a)-1`, `48 CFR 51-9.101-1`) |

## Setup

```bash
uv sync
```

Put your API key in `.env` (git-ignored); the generate commands load it with `--env-file`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Step 2: parse the XML into chunks (~20 s)

```bash
uv run python parse.py
```

One chunk per SECTION. It skips `[Reserved]` sections and sections under 200 characters,
and splits sections over 6,000 characters on paragraph boundaries. Parts 2 and up start with
`<heading> (continued)`, and a section keeps at most 10 parts. Tables become one row per line
with cells joined by ` | `. CITA, EDNOTE and SECAUTH are dropped; NOTEs are kept.
Each chunk is flagged `is_table_heavy` when more than half its text comes from tables.

## Step 3: build the BM25 index (~30 s, then loads in ~2 s)

```bash
uv run python retrieve.py --build
uv run python retrieve.py "How soon must I report a work-related fatality to OSHA?"
```

## Step 4: generate examples

Dry run first, then the full set. Rerunning **continues where it stopped**, so the full run
keeps the dry-run examples:

```bash
uv run --env-file .env python generate.py --n 5 --n-eval 2
uv run --env-file .env python generate.py --n 200 --n-eval 30
```

Flags: `--n`, `--n-eval`, `--k` (default 5), `--refusal-rate` (default 0.10), `--seed` (default 13).
To start over (for example after changing a prompt): `rm -r data/train data/eval`.

How it works:
- **Leakage-safe split:** train sources come from titles 1–44 and eval sources from titles 45–50.
  Retrieval searches all chunks.
- **Even spread:** each next source comes from the title with the fewest accepted examples.
  Sources must be sections under 20,000 characters that aren't table-heavy.
- **Questions:** Claude writes one question per source chunk, or says SKIP.
- **Answerable examples:** BM25 retrieves the top k. If the source isn't among them, it
  replaces the last result. Claude then answers using the exact same system prompt and
  user message that the training example contains.
- **Unanswerable examples (~10%):** k random chunks from other parts, plus the fixed refusal
  sentence from `prompts.py`.
- **Dropped answers:** an answer is dropped if it refuses, has no citations, or cites a
  section that isn't in its context.

Outputs:
- `data/train/train.jsonl`, `data/eval/eval.jsonl`: `{"messages": [...]}` for TRL's `SFTTrainer`
- `data/train/train_meta.jsonl`, `data/eval/eval_meta.jsonl`: source id, citation, title,
  type, question, context ids
- `data/*/attempts.jsonl`: every source tried, with its status and token usage. This file
  powers resume and the cost estimate.

## Tests

```bash
uv run pytest -q
```

## Step 5: check token lengths (local, no GPU)

```bash
uv run --group train check_lengths.py
```

With the Qwen3-4B-Instruct-2507 chat template, all 230 examples run from 1,007 to 7,171 tokens
(median 3,548, p95 5,951), with no outliers. Answers are short (median 180 tokens), so nearly
all of each example is retrieved regulation text. `max_length=8192` fits every example.

## Step 6: convert to prompt-completion format

```bash
uv run python convert.py
```

Writes `data/train/train_pc.jsonl` and `data/eval/eval_pc.jsonl` as
`{"prompt": [system, user], "completion": [assistant]}`. With this format TRL computes loss
on the answer only, not on the retrieved sections.

## Step 7: QLoRA fine-tuning on a rented GPU (24 GB+ NVIDIA)

Copy the repo, including `data/train` and `data/eval`, to the GPU box (RunPod: put it under
`/workspace` so it survives restarts). Then run these commands in order from the repo root:

```bash
# 1. Setup: installs uv, syncs deps (with the train group), checks that CUDA is visible
bash setup.sh

# 2. Baseline: base model on the 30 eval examples -> outputs/eval_base.jsonl
uv run --group train python infer.py

# 3. Train: 3 epochs, 75 optimizer steps -> outputs/adapter
uv run --group train python train.py

# 4. Fine-tuned: same eval with the adapter -> outputs/eval_finetuned.jsonl
uv run --group train python infer.py --adapter outputs/adapter
```

Before step 3 trains, it prints a **label check**: how many tokens in the first batch carry
loss, and their decoded text. That text should be just the answer plus `<|im_end|>`. If too
many tokens carry loss, the script stops before training.

Setup (`train.py`): 4-bit NF4 with double quantization and bf16 compute. LoRA r=16, alpha=32,
dropout 0.05, all linear layers. Batch 1 × 8 gradient accumulation, lr 2e-4 with cosine
schedule and 3% warmup, `paged_adamw_8bit`, gradient checkpointing. Eval loss is reported
after each epoch, and logs appear every 5 steps.

Flags:
- `train.py`: `--model --train-file --eval-file --output-dir --epochs --lr --max-length`
- `infer.py`: `--model --adapter --eval-file --output --max-new-tokens --limit`. Use `--limit 3`
  for a quick check.

Each line of `outputs/eval_*.jsonl` holds `question`, `type` (answerable/unanswerable),
`source_citation`, `generated`, `reference`, and token counts.

Copy `outputs/` back before you stop the pod.

