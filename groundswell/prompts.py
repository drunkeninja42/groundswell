"""The prompts, kept short on purpose: every token counts against 8K tokens a minute.

The stand-in recognises which call it is by the first words of the system prompt,
so keep those openings ("You answer questions" / "You check an answer") unchanged.
"""
from groundswell import config

NOT_IN_PAPERS = "NOT_IN_PAPERS"

DRAFT_SYSTEM = (
    "You answer questions about research papers using ONLY the passages given. "
    "Cite every claim with its passage id in square brackets, e.g. [AIAYN-c12]. "
    "Copy numbers exactly as written. Keep it under 120 words. "
    f"If the passages do not answer the question, reply exactly {NOT_IN_PAPERS}."
)

CHECK_SYSTEM = (
    "You check an answer against the passages it cites. Reply with JSON only: "
    '{"verdict": "pass" | "unsupported" | "incomplete" | "off_topic", "problem": "<short reason>"}. '
    "pass = it answers the question and every claim is supported by its cited passage. "
    "unsupported = some claim is not in its cited passage (name the claim). "
    "incomplete = it misses part of the question. "
    "off_topic = the passages are about something else than the question."
)


def format_passages(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{h['id']}] ({h['paper']}, {h['section']}, p.{h['page']})\n{h['text']}" for h in hits
    )


CONTEXTUALIZE_SYSTEM = (
    "Rewrite the user's follow-up question so it can be understood without the conversation. "
    "Keep names, numbers and technical terms exactly as written. "
    "If it already stands on its own, return it unchanged. Reply with the question only."
)


def contextualize_messages(question: str, history: list[dict]) -> list[dict]:
    turns = "\n".join(f"Q: {t['question']}\nA: {t['reply'][:config.HISTORY_REPLY_CHARS]}" for t in history)
    user = f"Conversation so far:\n{turns}\n\nFollow-up question: {question}"
    return [{"role": "system", "content": CONTEXTUALIZE_SYSTEM}, {"role": "user", "content": user}]


def draft_messages(question: str, hits: list[dict], feedback: str | None = None) -> list[dict]:
    user = f"Passages:\n{format_passages(hits)}\n\nQuestion: {question}"
    if feedback:
        user += f"\n\nYour previous answer failed a check: {feedback}. Write a corrected answer."
    return [{"role": "system", "content": DRAFT_SYSTEM}, {"role": "user", "content": user}]


def check_messages(question: str, answer: str, hits: list[dict]) -> list[dict]:
    user = f"Passages:\n{format_passages(hits)}\n\nQuestion: {question}\n\nAnswer to check:\n{answer}"
    return [{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": user}]


JUDGE_SYSTEM = (
    "You grade an answer to a question about research papers. Reply with JSON only: "
    '{"claims": [{"text": "<one factual claim from the answer>", "supported": true | false}], '
    '"correctness": "correct" | "partial" | "wrong"}. '
    "List every factual claim the answer makes. supported = the passages state it; "
    "judge this against the passages only, never against your own knowledge. "
    "correctness compares the answer with the expected answer: "
    "correct = the same facts; partial = a key fact is missing; "
    "wrong = a fact contradicts it or the answer misses the point. "
    "Ignore citation markers and differences in wording."
)


def judge_messages(question: str, answer: str, hits: list[dict], expected: str) -> list[dict]:
    user = (f"Passages:\n{format_passages(hits)}\n\nQuestion: {question}\n\n"
            f"Expected answer: {expected}\n\nAnswer to grade:\n{answer}")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


# --- Drafting eval questions (bench/draft_questions.py) -------------------------
QUESTION_SYSTEM = (
    "You write one exam question about the research-paper passage(s) given. Reply with JSON only. "
    "The question must be specific, stand on its own (never say 'the passage' or 'this paper' "
    "without naming the method or model), and have one clear answer. "
    "A quote must be copied exactly from the passage, 5 to 25 words, and contain the answer."
)

QUESTION_KINDS = {
    "lookup": 'Ask for one fact stated in the passage. JSON: {"question", "expected", "quote"}.',
    "table": 'Ask for one number from the table in the passage, naming its row and column. '
             'JSON: {"question", "expected", "quote"}.',
    "cross_paper": 'Ask how the two papers differ on one point they both address, naming each paper by its '
                   'title or its method. The expected answer states both sides. '
                   'JSON: {"question", "expected", "quote", "quote2"} with quote from passage 1 and quote2 '
                   'from passage 2.',
    "unanswerable": 'Ask a specific question on the same topic that the passage does NOT answer and that a '
                    'related paper is unlikely to answer either, such as an experiment the authors did not run. '
                    'expected starts with "Not reported." and says what is reported instead. '
                    'JSON: {"question", "expected"}.',
    "trap": 'Ask a question that contains a plausible but false assumption about the passage, such as a wrong '
            'number or a wrong attribution. The expected answer corrects the assumption. '
            'JSON: {"question", "expected", "quote"}.',
}


def question_messages(kind: str, chunks: list[dict], titles: dict[str, str]) -> list[dict]:
    """The paper's title is shown so the question can name it ("In Moshi, ...")."""
    passages = "\n\n".join(f'Passage {n}, from "{titles[c["paper"]]}" ({c["section"]}):\n{c["text"]}'
                           for n, c in enumerate(chunks, 1))
    return [{"role": "system", "content": f"{QUESTION_SYSTEM} {QUESTION_KINDS[kind]}"},
            {"role": "user", "content": passages}]
