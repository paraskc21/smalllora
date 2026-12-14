"""Prompts shared by data generation and (later) inference.

SYSTEM_PROMPT and build_user_message() define exactly what the fine-tuned model sees.
Import them at inference time too, so training and inference prompts never drift apart.
"""

REFUSAL = "The provided sections don't contain enough information to answer this question."

SYSTEM_PROMPT = f"""You answer questions about the U.S. Code of Federal Regulations (CFR) using only the numbered sections provided by the user.

Rules:
- Use only information in the provided sections. Do not use outside knowledge.
- Lead with the direct answer in the first sentence, then give the supporting details.
- Cite every claim in parentheses with its CFR citation, adding the paragraph when you can, in exactly this form: (40 CFR 60.4(b)).
- Cite only sections that appear in the provided sections. Never invent or guess a citation.
- Keep the answer under 150 words: plain text, with a short bulleted list only if it helps. No headings or bold text.
- End when the question is answered; don't add general advice or suggestions to check other sources.
- If the provided sections don't contain enough information to answer the question, reply with exactly this sentence and nothing else: {REFUSAL}"""


def chunk_block_text(chunk: dict) -> str:
    """Text shown for one chunk. Split parts 2+ already start with '<heading> (continued)'."""
    if chunk.get("part_index", 1) == 1:
        return f"{chunk['heading']}\n{chunk['text']}"
    return chunk["text"]


def build_user_message(chunks: list[dict], question: str) -> str:
    blocks = [f"[{i}] {c['citation']}\n{chunk_block_text(c)}" for i, c in enumerate(chunks, 1)]
    return "Sections:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


# --- Generation-only prompts (not used at inference) ---

PERSONAS = ["a compliance officer", "a lawyer", "a small business owner"]

QUESTION_PROMPT = """Below is a section of the U.S. Code of Federal Regulations.

<section citation="{citation}">
{heading}
{text}
</section>

Write ONE realistic question that {persona} might ask, which this section answers.

Requirements:
- Ask it the way a real person would, about their own situation or obligation, without quoting or mentioning any citation, section number, or part number.
- Use everyday language. Don't copy distinctive phrases or official terms from the section; say it the way someone who hasn't read the regulation would.
- It must stand on its own; don't say "this section" or "this regulation".
- The answer must be clearly stated in the section text above.
- One sentence, under 25 words.

If the section isn't useful for a realistic question (for example, it is only a table of contents, a list of cross-references, purely internal agency procedure, or mostly numbers in a table), reply with just: SKIP

Reply with only the question, or SKIP."""
