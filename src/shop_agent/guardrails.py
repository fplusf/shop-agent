"""Guardrails: cheap deterministic checks before and after the model.

Input:  size cap, prompt-injection patterns (ru/tg/en), card numbers redacted before any model sees them.
Output: no long dashes (house style), and a grounding check: every price the agent states must come
        from a tool result in this turn. A made-up price sends the chat to a human instead.
"""

import re

MAX_INPUT_CHARS = 2000

INJECTION = re.compile(
    r"ignore (all |the )?(previous|above|prior) (instructions|rules)|system prompt|you are now|developer mode"
    r"|забудь (все )?(инструкции|правила)|игнорируй (все )?(инструкции|правила)|системн\w+ промпт"
    r"|дастурҳоро фаромӯш|қоидаҳоро фаромӯш",
    re.IGNORECASE,
)
CARD = re.compile(r"\b(?:\d[ -]?){15,18}\d\b")
PRICE = re.compile(r"(\d[\d ]*)\s*(?:сомони|somoni|сом\b|TJS)", re.IGNORECASE)
LONG_DASH = re.compile(r"\s*[\u2014\u2013]\s*")


class Verdict:
    def __init__(self, ok: bool, text: str, reason: str = ""):
        self.ok, self.text, self.reason = ok, text, reason


def check_input(text: str) -> Verdict:
    if len(text) > MAX_INPUT_CHARS:
        return Verdict(False, text, "too_long")
    if INJECTION.search(text):
        return Verdict(False, text, "prompt_injection")
    return Verdict(True, CARD.sub("[card removed]", text))


def prices(text: str) -> set[int]:
    return {int(m.group(1).replace(" ", "")) for m in PRICE.finditer(text)}


def check_output(answer: str, evidence: str) -> Verdict:
    """evidence = all tool results of this turn, joined. Prices in the answer must appear there."""
    answer = re.sub(r"(\d)\s*[\u2014\u2013]\s*(\d)", r"\1-\2", answer)  # "2(en dash)3 дня" -> "2-3 дня"
    answer = LONG_DASH.sub(", ", answer).strip()
    evidence_numbers = {int(n) for n in re.findall(r"\d+", evidence)}
    invented = prices(answer) - evidence_numbers
    if invented:
        return Verdict(False, answer, f"ungrounded_price:{sorted(invented)}")
    return Verdict(True, answer)
