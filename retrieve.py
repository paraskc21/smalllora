"""Step 3: BM25 retrieval over all chunks (heading + text), using bm25s.

Usage:
    uv run python retrieve.py --build                      # build and save the index
    uv run python retrieve.py "When must I report a work-related fatality?" -k 5

In code:
    from retrieve import retrieve
    chunks = retrieve("When must I report a work-related fatality?", k=5)

The index is saved to data/processed/bm25/ and rebuilt automatically if
chunks.jsonl has changed since it was built.
"""

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import bm25s
import Stemmer

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
INDEX_DIR = Path("data/processed/bm25")

_stemmer = Stemmer.Stemmer("english")


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def _tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False)


def _fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"size": st.st_size, "mtime": st.st_mtime}


class Retriever:
    def __init__(self, chunks_path: Path = CHUNKS_PATH, index_dir: Path = INDEX_DIR):
        self.chunks = load_chunks(chunks_path)
        self.by_id = {c["id"]: c for c in self.chunks}
        stamp = index_dir / "chunks_fingerprint.json"

        if stamp.exists() and json.loads(stamp.read_text()) == _fingerprint(chunks_path):
            self.bm25 = bm25s.BM25.load(str(index_dir))
        else:
            print(f"Building BM25 index over {len(self.chunks):,} chunks ...", flush=True)
            t0 = time.time()
            corpus = [f"{c['heading']}\n{c['text']}" for c in self.chunks]
            self.bm25 = bm25s.BM25()
            self.bm25.index(_tokenize(corpus), show_progress=False)
            index_dir.mkdir(parents=True, exist_ok=True)
            self.bm25.save(str(index_dir))
            stamp.write_text(json.dumps(_fingerprint(chunks_path)))
            print(f"Index built and saved to {index_dir} in {time.time() - t0:.0f}s", flush=True)

    def retrieve(self, question: str, k: int = 5) -> list[dict]:
        """Top-k chunks for the question, best first."""
        doc_ids, _scores = self.bm25.retrieve(_tokenize([question]), k=k, show_progress=False)
        return [self.chunks[i] for i in doc_ids[0]]


@lru_cache(maxsize=1)
def default_retriever() -> Retriever:
    return Retriever()


def retrieve(question: str, k: int = 5) -> list[dict]:
    return default_retriever().retrieve(question, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--build", action="store_true", help="build (or load) the index and exit")
    args = ap.parse_args()

    r = default_retriever()
    if args.build or not args.question:
        print(f"Index ready: {len(r.chunks):,} chunks")
        return
    t0 = time.time()
    results = r.retrieve(args.question, args.k)
    print(f"Top {args.k} for: {args.question!r} ({(time.time() - t0) * 1000:.0f} ms)\n")
    for rank, c in enumerate(results, 1):
        print(f"[{rank}] {c['citation']} ({c['id']}) {c['heading']}")
        print("    " + c["text"][:200].replace("\n", " ") + " ...\n")


if __name__ == "__main__":
    main()
