"""Step 4: generate RAG training and eval examples with Claude.

Usage:
    uv run --env-file .env python generate.py --n 5 --n-eval 2      # dry run
    uv run --env-file .env python generate.py                       # full run (200 train, 30 eval)

Train sources come only from titles 1-44, eval sources only from titles 45-50.
For each source chunk: Claude writes a question -> BM25 retrieves k chunks (source forced in)
-> Claude answers from those chunks with citations. About --refusal-rate of the examples
instead get k random unrelated chunks and the fixed refusal answer.

Resumable: every attempted chunk is logged, so rerunning continues where it stopped
without duplicates. Delete data/train and data/eval to start over.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import anthropic

from prompts import PERSONAS, QUESTION_PROMPT, REFUSAL, SYSTEM_PROMPT, build_user_message
from retrieve import Retriever

MODEL = "claude-sonnet-5-5"
# $ per million tokens for claude-sonnet-5-5
PRICE = {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50}

TRAIN_TITLES = set(range(1, 45))
EVAL_TITLES = set(range(45, 51))
MAX_SOURCE_CHARS = 20_000  # only sections shorter than this are used as question sources


# ---------------------------------------------------------------- citation check

# "40 CFR 60.4(b)", "26 CFR 1.167(a)-1", "48 CFR 51-9.101-1", "40 CFR part 60", "40 C.F.R. § 60.4"
CFR_RE = re.compile(r"\b(\d{1,2})\s*C\.?\s?F\.?\s?R\.?\s*(?:§§?\s*)?(part\s+\S+|\S+)", re.I)
# Bare section references without a title: "§ 60.4(b)"
SECTION_RE = re.compile(r"§§?\s*(\d\S*)")


def _section_matches(mention: str, number: str) -> bool:
    """Does the cited text (e.g. '1.167(a)-1(b)).') refer to section `number`?"""
    if not mention.startswith(number):
        return False
    rest = mention[len(number):]
    if re.match(r"[A-Za-z0-9]|[.\-]\w", rest):  # a longer number: 60.4 vs 60.41 or 60.4-1
        return False
    if re.match(r"(\([A-Za-z0-9]+\))+-\w", rest):  # a different section: 1.167 vs 1.167(a)-1
        return False
    return True


def find_invalid_citations(answer: str, context: list[dict]) -> list[str]:
    """Return every CFR citation in `answer` that doesn't point to a section in `context`."""
    sections = {(c["title_number"], c["section_number"]) for c in context}
    parts = {(c["title_number"], c["part"]) for c in context}
    invalid = []

    for m in CFR_RE.finditer(answer):
        title, mention = int(m.group(1)), m.group(2)
        bare = mention.rstrip(").,;:")
        if mention.lower().startswith("part") or re.fullmatch(r"\d+", bare):
            ok = (title, re.sub(r"(?i)^part\s+", "", bare)) in parts
        else:
            ok = any(t == title and _section_matches(mention, n) for t, n in sections)
        if not ok:
            invalid.append(m.group(0))

    for m in SECTION_RE.finditer(CFR_RE.sub(" ", answer)):
        if not any(_section_matches(m.group(1), n) for _, n in sections):
            invalid.append(m.group(0))
    return invalid


def count_citations(answer: str) -> int:
    return len(CFR_RE.findall(answer))


# ---------------------------------------------------------------- Claude calls

class Claude:
    def __init__(self):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set (see README: put it in .env and use `uv run --env-file .env`).")
        # The SDK retries 429/5xx/connection errors with exponential backoff.
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=6)
        self.run_usage = Counter()

    def ask(self, prompt: str, *, system: str | None = None, effort: str, max_tokens: int):
        """Returns (text, stop_reason, usage dict). Retries longer outages before giving up."""
        kwargs = dict(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort},
            # If a safety classifier declines, the API reruns the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if system:
            kwargs["system"] = system

        for attempt in range(4):
            try:
                resp = self.client.beta.messages.create(**kwargs)
                break
            except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
                if attempt == 3:
                    raise
                wait = 30 * 2**attempt
                print(f"    API error ({type(e).__name__}), waiting {wait}s and retrying ...", flush=True)
                time.sleep(wait)

        u = resp.usage
        usage = {
            "input": u.input_tokens,
            "output": u.output_tokens,
            "cache_read": u.cache_read_input_tokens or 0,
            "cache_write": u.cache_creation_input_tokens or 0,
        }
        self.run_usage.update(usage)
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, resp.stop_reason, usage


def cost(usage: dict) -> float:
    return sum(usage.get(k, 0) * PRICE[k] for k in PRICE) / 1_000_000


# ---------------------------------------------------------------- files and resume

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def section_key(chunk_id: str) -> str:
    """'29-1904.7#p2' -> '29-1904.7'"""
    return chunk_id.split("#")[0]


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class SplitFiles:
    """data/<split>/<split>.jsonl, <split>_meta.jsonl and attempts.jsonl, kept consistent."""

    def __init__(self, out_dir: Path, name: str):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.examples = out_dir / f"{name}.jsonl"
        self.meta = out_dir / f"{name}_meta.jsonl"
        self.attempts = out_dir / "attempts.jsonl"

        # If a previous run died between writing an example and its meta, trim to the shorter.
        examples, meta = read_jsonl(self.examples), read_jsonl(self.meta)
        if len(examples) != len(meta):
            keep = min(len(examples), len(meta))
            print(f"  Repairing {out_dir}: keeping the first {keep} complete examples")
            for path, rows in ((self.examples, examples), (self.meta, meta)):
                path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:keep]))

    def load(self):
        meta = read_jsonl(self.meta)
        attempts = read_jsonl(self.attempts)
        # Track by section (not part), so one section never yields two examples.
        attempted = {section_key(a["source_id"]) for a in attempts} | {section_key(m["source_id"]) for m in meta}
        return meta, attempts, attempted

    def save_example(self, messages: list[dict], meta: dict) -> None:
        append_jsonl(self.examples, {"messages": messages})
        append_jsonl(self.meta, meta)


# ---------------------------------------------------------------- sampling

def source_pools(chunks: list[dict], titles: set[int], seed: int) -> dict[int, list[dict]]:
    """Eligible source chunks per title, in a fixed shuffled order."""
    pools = defaultdict(list)
    for c in chunks:
        if (c["title_number"] in titles and c["section_chars"] < MAX_SOURCE_CHARS
                and not c["is_table_heavy"]):
            pools[c["title_number"]].append(c)
    for t, pool in pools.items():
        random.Random(f"{seed}:pool:{t}").shuffle(pool)
    return dict(pools)


def is_refusal_slot(i: int, rate: float) -> bool:
    """Spread refusals evenly: slot i is a refusal when round(i*rate) steps up. ~rate overall."""
    return int((i + 1) * rate + 0.5) > int(i * rate + 0.5)


def random_unrelated(chunks: list[dict], source: dict, k: int, rng: random.Random) -> list[dict]:
    picked, seen = [], set()
    while len(picked) < k:
        c = chunks[rng.randrange(len(chunks))]
        same_part = (c["title_number"], c["part"]) == (source["title_number"], source["part"])
        if not same_part and c["id"] not in seen:
            picked.append(c)
            seen.add(c["id"])
    return picked


# ---------------------------------------------------------------- one example

def make_example(source, refusal, args, claude, retriever):
    """Returns (status, messages, meta, usage). status is 'ok' or a reason for skipping."""
    usage = Counter()
    rng = random.Random(f"{args.seed}:{source['id']}")
    persona = rng.choice(PERSONAS)

    q_prompt = QUESTION_PROMPT.format(
        citation=source["citation"], heading=source["heading"], text=source["text"], persona=persona
    )
    question, stop, u = claude.ask(q_prompt, effort="low", max_tokens=4000)
    usage.update(u)
    if stop != "end_turn" or not question:
        return f"question_{stop}", None, None, usage
    if question.upper().startswith("SKIP"):
        return "skip", None, None, usage
    if "CFR" in question or "§" in question:
        return "question_has_citation", None, None, usage

    if refusal:
        context = random_unrelated(retriever.chunks, source, args.k, rng)
        answer = REFUSAL
    else:
        context = retriever.retrieve(question, args.k)
        if source["id"] not in {c["id"] for c in context}:
            context[-1] = source
        answer, stop, u = claude.ask(
            build_user_message(context, question), system=SYSTEM_PROMPT, effort="medium", max_tokens=8000
        )
        usage.update(u)
        if stop != "end_turn" or not answer:
            return f"answer_{stop}", None, None, usage
        if answer == REFUSAL or REFUSAL in answer:
            return "answer_refused", None, None, usage
        if count_citations(answer) == 0:
            return "no_citations", None, None, usage
        if find_invalid_citations(answer, context):
            return "invalid_citation", None, None, usage

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(context, question)},
        {"role": "assistant", "content": answer},
    ]
    meta = {
        "source_id": source["id"],
        "citation": source["citation"],
        "title": source["title_number"],
        "type": "unanswerable" if refusal else "answerable",
        "question": question,
        "context_ids": [c["id"] for c in context],
        "source_rank": None if refusal else 1 + [c["id"] for c in context].index(source["id"]),
        "persona": persona,
    }
    return "ok", messages, meta, usage


def run_split(name, titles, n, out_dir, args, claude, retriever):
    files = SplitFiles(out_dir, name)
    meta, attempts, attempted = files.load()
    accepted = Counter(m["title"] for m in meta)
    pools = source_pools(retriever.chunks, titles, args.seed)
    title_order = sorted(pools)
    random.Random(f"{args.seed}:titles:{name}").shuffle(title_order)  # tie-break order
    next_idx = {t: 0 for t in pools}
    prior_cost = sum(cost(a.get("usage", {})) for a in attempts)

    print(f"\n=== {name}: {len(meta)}/{n} done, titles {min(titles)}-{max(titles)} "
          f"({len(pools)} with sources) ===", flush=True)

    while len(meta) < n:
        # Pick the title with the fewest accepted examples so far (spreads sources evenly).
        open_titles = [t for t in title_order if next_idx[t] < len(pools[t])]
        if not open_titles:
            print("  Ran out of source chunks.")
            break
        t = min(open_titles, key=lambda t: accepted[t])
        source = pools[t][next_idx[t]]
        next_idx[t] += 1
        if section_key(source["id"]) in attempted:
            continue

        slot = len(meta)
        refusal = is_refusal_slot(slot, args.refusal_rate)
        status, messages, record, usage = make_example(source, refusal, args, claude, retriever)

        if status == "ok":
            files.save_example(messages, record)
            meta.append(record)
            accepted[t] += 1
        append_jsonl(files.attempts, {"source_id": source["id"], "status": status, "usage": dict(usage)})
        attempted.add(section_key(source["id"]))

        label = f"ok ({record['type']})" if status == "ok" else status
        print(f"  [{name} {len(meta):>3}/{n}] {source['citation']:<22} {label:<22} "
              f"run cost ${cost(claude.run_usage):.2f}", flush=True)

    attempts = read_jsonl(files.attempts)
    statuses = Counter(a["status"] for a in attempts)
    total_cost = sum(cost(a.get("usage", {})) for a in attempts)
    print(f"  {name}: {len(meta)} examples | attempts by status: {dict(statuses)} | "
          f"cost to date ${total_cost:.2f} (${total_cost - prior_cost:.2f} this run)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="number of training examples")
    ap.add_argument("--n-eval", type=int, default=30, help="number of eval examples")
    ap.add_argument("--k", type=int, default=5, help="chunks of context per example")
    ap.add_argument("--refusal-rate", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    claude = Claude()
    retriever = Retriever()
    run_split("train", TRAIN_TITLES, args.n, Path("data/train"), args, claude, retriever)
    run_split("eval", EVAL_TITLES, args.n_eval, Path("data/eval"), args, claude, retriever)

    u = claude.run_usage
    print(f"\nThis run: {u['input']:,} input + {u['output']:,} output tokens "
          f"-> estimated cost ${cost(u):.2f} ({MODEL}: ${PRICE['input']}/M in, ${PRICE['output']}/M out)")


if __name__ == "__main__":
    main()
