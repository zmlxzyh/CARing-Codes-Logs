"""Shared CoT normalization for EHR thinking evaluation and monitoring."""

import re


FULL_SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+>")
ANSWER_SEPARATOR = "\n</think>\n\n"


def normalize_cot_completion(raw_text):
    """Normalize the first reasoning block and report format diagnostics.

    The normalized prefix deliberately has no closing tag. Callers append
    ``ANSWER_SEPARATOR`` before an answer SID.
    """
    raw_text = "" if raw_text is None else str(raw_text)
    close_position = raw_text.find("</think>")
    closed_by_model = close_position >= 0
    body = raw_text[:close_position] if closed_by_model else raw_text
    stripped_body = body.strip()
    opened_by_model = stripped_body.startswith("<think>")
    open_tag_count = raw_text.count("<think>")
    cot = stripped_body
    if opened_by_model:
        cot = cot[len("<think>") :].lstrip()
    # Keep the human-readable CoT tag-free even for malformed repeated opens.
    cot = cot.replace("<think>", "").strip()
    cot_prefix = "<think>" + (f"\n{cot}" if cot else "")

    return {
        "cot": cot,
        "raw_reasoning_completion": raw_text,
        "cot_closed_by_model": closed_by_model,
        "cot_forced_close": not closed_by_model,
        "cot_opened_by_model": opened_by_model,
        "cot_forced_open": not opened_by_model,
        "cot_empty": not bool(cot),
        "cot_repeated_open_tag": open_tag_count > 1,
        "cot_open_tag_count": open_tag_count,
        "cot_close_tag_count": raw_text.count("</think>"),
        "cot_prefix": cot_prefix,
    }
