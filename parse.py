"""Step 2: parse eCFR XML into section-level chunks.

Usage:
    uv run python parse.py                      # all titles -> data/processed/chunks.jsonl
    uv run python parse.py --titles 1 29        # just some titles (handy for testing)

Each SECTION (DIV8 TYPE="SECTION") becomes one chunk. Long sections are split on
paragraph boundaries into parts of at most ~6,000 characters (capped at 10 parts).
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lxml import etree

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/chunks.jsonl")

MIN_CHARS = 200  # skip sections with less text than this
MAX_CHARS = 6000  # split sections longer than this
MAX_PARTS = 10  # keep at most this many parts per section (drop the rest)
TABLE_HEAVY = 0.5  # a section is "table heavy" if more than half its text comes from tables

# Elements we drop entirely: Federal Register history, editorial notes, section authority.
SKIP_TAGS = {"HEAD", "CITA", "EDNOTE", "SECAUTH"}
# Inline formatting: part of the surrounding paragraph, not a paragraph of its own.
INLINE_TAGS = {"I", "E", "B", "sup", "sub", "SU", "br", "strong", "em", "FR", "FTREF", "AC", "a", "img"}


def norm(text: str) -> str:
    """Collapse all whitespace to single spaces."""
    return " ".join(text.split())


def table_rows(table) -> list[str]:
    """One line per table row, cells joined with ' | '."""
    rows = []
    caption = table.find("CAPTION")
    if caption is not None and norm("".join(caption.itertext())):
        rows.append(norm("".join(caption.itertext())))
    for tr in table.iter("TR"):
        cells = [norm("".join(c.itertext())) for c in tr if c.tag in ("TH", "TD")]
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def blocks(el, out: list[tuple[str, bool]]) -> None:
    """Walk a section's body and collect (paragraph_text, is_table) pairs."""
    for child in el:
        if not isinstance(child.tag, str) or child.tag in SKIP_TAGS:
            pass
        elif child.tag == "TABLE":
            out.extend((row, True) for row in table_rows(child))
        elif any(isinstance(g.tag, str) and g.tag not in INLINE_TAGS for g in child):
            # A container (NOTE, EXTRACT, DIV, EXAMPLE, ...): keep its own text, then recurse.
            if child.text and child.text.strip():
                out.append((norm(child.text), False))
            blocks(child, out)
        else:
            text = norm("".join(child.itertext()))
            if text:
                out.append((text, False))
        # Text that follows a child inside a container (rare, but don't lose it).
        if child.tail and child.tail.strip() and el.tag != "DIV8":
            out.append((norm(child.tail), False))


HEAD_RE = re.compile(r"^(?:§§?|Sec\.|Section)\s*\S.*?\s{2,}(.*)$", re.S)


def clean_heading(head: str) -> str:
    """'§ 1904.7   General recording criteria.' -> 'General recording criteria.'"""
    head = head.strip()
    m = HEAD_RE.match(head)
    return norm(m.group(1)) if m else norm(head)


def split_paragraphs(paras: list[str], limit: int) -> list[list[str]]:
    """Greedily pack paragraphs into groups of at most `limit` characters.
    A single paragraph longer than the limit is cut at word boundaries."""
    pieces = []
    for p in paras:
        while len(p) > limit:
            cut = p.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.append(p[:cut])
            p = p[cut:].strip()
        pieces.append(p)

    groups, current, size = [], [], 0
    for p in pieces:
        if current and size + len(p) + 1 > limit:
            groups.append(current)
            current, size = [], 0
        current.append(p)
        size += len(p) + 1
    if current:
        groups.append(current)
    return groups


def section_to_chunks(el, title: int, seen_ids: Counter, stats: Counter) -> list[dict]:
    number = el.get("N", "").strip()
    raw_head = el.findtext("HEAD") or ""
    heading = clean_heading(raw_head)

    part_el = el.getparent()
    while part_el is not None and part_el.get("TYPE") != "PART":
        part_el = part_el.getparent()
    part = part_el.get("N") if part_el is not None else ""

    pairs: list[tuple[str, bool]] = []
    blocks(el, pairs)
    paras = [p for p, _ in pairs]
    text = "\n".join(paras)
    total = len(text)

    if "[Reserved]" in raw_head or re.fullmatch(r"\[?Reserved\.?\]?", text.strip(), re.I):
        stats["skipped_reserved"] += 1
        return []
    if total < MIN_CHARS:
        stats["skipped_short"] += 1
        return []

    table_chars = sum(len(p) + 1 for p, is_table in pairs if is_table)
    is_table_heavy = table_chars / max(total, 1) > TABLE_HEAVY

    # Stable, unique id. Section numbers occasionally repeat within a title.
    base_id = f"{title}-{re.sub(r'\s+', '', number)}"
    seen_ids[base_id] += 1
    if seen_ids[base_id] > 1:
        base_id += f"_{seen_ids[base_id]}"

    groups = split_paragraphs(paras, MAX_CHARS) if total > MAX_CHARS else [paras]
    truncated = len(groups) > MAX_PARTS
    if truncated:
        stats["truncated_sections"] += 1
        groups = groups[:MAX_PARTS]
    if len(groups) > 1:
        stats["split_sections"] += 1

    chunks = []
    for i, group in enumerate(groups, start=1):
        body = "\n".join(group)
        if i > 1:
            body = f"{heading} (continued)\n{body}"
        chunks.append(
            {
                "id": base_id if len(groups) == 1 else f"{base_id}#p{i}",
                "title_number": title,
                "part": part,
                "section_number": number,
                "citation": f"{title} CFR {number}",
                "heading": heading,
                "text": body,
                "part_index": i,
                "n_parts": len(groups),
                "section_chars": total,
                "is_table_heavy": is_table_heavy,
                "truncated": truncated,
            }
        )
    return chunks


def parse_title(path: Path, title: int, stats: Counter):
    """Stream one title file, yielding chunks, clearing parsed elements as we go."""
    seen_ids: Counter = Counter()
    for _, el in etree.iterparse(str(path), events=("end",), tag="DIV8", huge_tree=True):
        if el.get("TYPE") == "SECTION":
            stats["sections"] += 1
            yield from section_to_chunks(el, title, seen_ids, stats)
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]


def title_files(raw_dir: Path) -> list[tuple[int, Path]]:
    files = [(int(p.stem.split("-")[1]), p) for p in raw_dir.glob("title-*.xml")]
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--titles", type=int, nargs="*", help="only parse these title numbers")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_title: dict[int, Counter] = defaultdict(Counter)

    with args.out.open("w") as f:
        for title, path in title_files(args.raw_dir):
            if args.titles and title not in args.titles:
                continue
            stats = per_title[title]
            for chunk in parse_title(path, title, stats):
                stats["chunks"] += 1
                stats["table_heavy_chunks"] += chunk["is_table_heavy"]
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            print(f"Title {title:>2}: {stats['chunks']:>6} chunks from {stats['sections']:>6} sections", flush=True)

    cols = ["sections", "chunks", "skipped_reserved", "skipped_short", "split_sections",
            "truncated_sections", "table_heavy_chunks"]
    print("\n" + "title  " + "  ".join(f"{c:>18}" for c in cols))
    total = Counter()
    for title in sorted(per_title):
        total.update(per_title[title])
        print(f"{title:>5}  " + "  ".join(f"{per_title[title][c]:>18}" for c in cols))
    print("total  " + "  ".join(f"{total[c]:>18}" for c in cols))
    print(f"\nWrote {total['chunks']} chunks to {args.out}")


if __name__ == "__main__":
    main()
