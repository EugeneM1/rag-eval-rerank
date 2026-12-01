"""The "G" in RAG: have Claude answer using ONLY the retrieved passages."""

import os

DEFAULT_MODEL = os.environ.get("RAG_MODEL", "claude-haiku-5-5")

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite the passages you used with bracketed numbers like [1] or [2][3]. "
    "If the passages do not contain the answer, say so plainly instead of guessing."
)


def build_prompt(question, passages):
    """Put the retrieved passages and the question into one message.

    Numbering the passages is what makes citations possible: the model can
    point at [2], and we can show the reader exactly which passage that was.
    """
    numbered = "\n\n".join(f"[{number}] {text}" for number, text in enumerate(passages, start=1))
    return f"Passages:\n\n{numbered}\n\nQuestion: {question}"


def answer(question, passages, client=None, model=DEFAULT_MODEL):
    """Ask Claude the question, grounded in the passages. Returns the answer text."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    response = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, passages)}],
    )
    return response.content[0].text
