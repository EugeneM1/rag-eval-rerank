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


def response_text(response):
    """Pull the written answer out of a Claude response.

    A response is a list of "blocks". Newer models may put a thinking block
    (their private reasoning) before the text block, so we cannot just take
    the first block. We keep only the blocks whose type is "text".
    """
    return "".join(block.text for block in response.content if block.type == "text").strip()


def answer(question, passages, client=None, model=DEFAULT_MODEL):
    """Ask Claude the question, grounded in the passages. Returns the answer text."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    response = client.messages.create(
        model=model,
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, passages)}],
    )
    return response_text(response)


def cited_numbers(answer_text, passage_count):
    """Find which passages an answer cites, e.g. "Yes [1][3]." -> [1, 3].

    Numbers that point at a passage that does not exist are dropped, so a
    made-up citation like [9] (when only 5 passages were given) never counts.
    """
    import re

    numbers = {int(match) for match in re.findall(r"\[(\d+)\]", answer_text)}
    return sorted(number for number in numbers if 1 <= number <= passage_count)


JUDGE_PROMPT = """You are grading an answer produced by a question-answering system.

Passages the system was given:

{passages}

Question: {question}

Answer to grade: {answer}

Is every factual claim in the answer supported by the passages? An answer that
says the passages do not contain the answer counts as supported.
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""


def judge_faithfulness(question, passages, answer_text, client=None, model=DEFAULT_MODEL):
    """Ask Claude whether an answer sticks to its sources. Returns True or False.

    This is "LLM as judge": a second model call that grades the first one.
    It catches hallucination, the failure RAG exists to prevent: an answer
    that sounds right but says things the retrieved passages never said.
    """
    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    numbered = "\n\n".join(f"[{number}] {text}" for number, text in enumerate(passages, start=1))
    response = client.messages.create(
        model=model,
        max_tokens=1000,  # leaves room for the model to think before its one-word verdict
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(passages=numbered, question=question, answer=answer_text),
            }
        ],
    )
    verdict = response_text(response).upper()
    # Check for UNSUPPORTED first, because the word SUPPORTED is inside it.
    return "UNSUPPORTED" not in verdict and "SUPPORTED" in verdict
