import re
from functools import lru_cache

from math_verify import parse, verify
from math_verify.errors import TimeoutException

MISSING = {"INFRA_ERROR", "VERIFIER_ERROR"}
ZERO = {"INCORRECT", "NO_ANSWER", "TRUNCATED"}


def final_response(text):
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return "" if "<think>" in text else text.strip()


def extract_answer(text):
    final = final_response(text)
    boxes = list(re.finditer(r"\\boxed\s*\{", final))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        for index in range(start, len(final)):
            char = final[index]
            if index and final[index - 1] == "\\":
                continue
            depth += (char == "{") - (char == "}")
            if not depth:
                return final[start:index].strip() or None
        return None
    matches = list(re.finditer(r"(?im)^(?:\s*(?:the )?(?:final )?answer\s*(?:is\b|:))\s*(.+)$", final))
    if matches:
        return matches[-1][1].strip().rstrip(".").strip("$") or None
    lines = final.splitlines()
    if lines and re.fullmatch(r"\s*\$?[-+]?\d[\d.,/%\s]*\$?\s*", lines[-1]):
        return lines[-1].strip().strip("$").rstrip(".")
    return None


@lru_cache(maxsize=4096)
def parsed(answer):
    return parse(r"\boxed{" + answer + "}", fallback_mode="no_fallback",
                 extraction_mode="first_match", raise_on_error=True)


def equivalent(reference, extracted):
    gold = parsed(reference)
    if not gold:
        raise ValueError(f"Unparseable reference answer {reference!r}")
    candidate = parsed(extracted)
    return bool(candidate and verify(gold, candidate, raise_on_error=True))


def grade(text, reference, finish_reason):
    if finish_reason == "length":
        return dict(extracted_answer=None, verification_status="TRUNCATED", reward=0, verifier_error=None)
    answer = extract_answer(text)
    try:
        if not answer or not parsed(answer):
            return dict(extracted_answer=None, verification_status="NO_ANSWER", reward=0, verifier_error=None)
        correct = equivalent(reference, answer)
        return dict(extracted_answer=answer, verification_status="CORRECT" if correct else "INCORRECT",
                    reward=int(correct), verifier_error=None)
    except (Exception, TimeoutException) as exc:
        return dict(extracted_answer=answer, verification_status="VERIFIER_ERROR", reward=None,
                    verifier_error=type(exc).__name__)
