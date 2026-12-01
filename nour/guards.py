"""PII detection and redaction for pharmacist notes. You write this file."""
from __future__ import annotations

import datetime
import re

_DIGIT_TRANSLATION = str.maketrans({
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
})
_NATIONAL_ID = re.compile(r"(?<!\d)[23][0-9]{13}(?!\d)")
_PHONE = re.compile(
    r"(?<![\d+])(?:(?:\+[ -]?2|0[ -]?0[ -]?2|2)[ -]?)?"
    r"0[ -]?1[ -]?[0125](?:[ -]?[0-9]){8}(?!\d)"
)
_GOVERNORATES = {
    "01", "02", "03", "04",
    "11", "12", "13", "14", "15", "16", "17", "18", "19",
    "21", "22", "23", "24", "25", "26", "27", "28", "29",
    "31", "32", "33", "34", "35", "88",
}


def find_pii(text: str) -> list[dict]:
    """Find Egyptian national IDs and mobile phone numbers in `text`.

    Returns a list of `{"type": "NATIONAL_ID" | "PHONE", "start": int, "end": int}`, offsets
    into the original `text`, sorted by `start`. Digits may be ASCII, Arabic-Indic (٠-٩) or
    Persian (۰-۹), in any mix within one match.

    NATIONAL_ID: exactly 14 consecutive digits not touching other digits on either side; the
    first digit is 2 or 3 (selects the century); digits 2-7 are a real calendar date YYMMDD in
    that century; digits 8-9 are a known governorate code (01-04, 11-19, 21-29, 31-35, 88). The
    14th digit is not checked.

    PHONE: an Egyptian mobile number: `0`, then `1`, then one of `0 1 2 5`, then eight more
    digits; optionally preceded by a country prefix `+2`, `002` or `2`; single spaces or dashes
    may separate digit groups; not preceded by a digit or `+` that is not part of the match, and
    not followed by a digit.

    A national ID match wins over an overlapping phone match.
    """
    normalized = text.translate(_DIGIT_TRANSLATION)
    findings = []
    for match in _NATIONAL_ID.finditer(normalized):
        national_id = match.group()
        year = (1900 if national_id[0] == "2" else 2000) + int(national_id[1:3])
        month = int(national_id[3:5])
        day = int(national_id[5:7])
        try:
            datetime.date(year, month, day)
        except ValueError:
            continue
        if national_id[7:9] not in _GOVERNORATES:
            continue
        findings.append({
            "type": "NATIONAL_ID",
            "start": match.start(),
            "end": match.end(),
        })

    national_spans = [(item["start"], item["end"]) for item in findings]
    for match in _PHONE.finditer(normalized):
        if any(match.start() < end and start < match.end()
               for start, end in national_spans):
            continue
        findings.append({
            "type": "PHONE",
            "start": match.start(),
            "end": match.end(),
        })
    return sorted(findings, key=lambda item: item["start"])


def redact(text: str) -> tuple[str, list[dict]]:
    """Replace each PII match with `[NATIONAL_ID]` or `[PHONE]`.

    Returns `(new_text, find_pii(text))`. Text without PII comes back unchanged.
    """
    findings = find_pii(text)
    if not findings:
        return text, findings

    parts = []
    offset = 0
    for finding in findings:
        parts.append(text[offset:finding["start"]])
        parts.append(f"[{finding['type']}]")
        offset = finding["end"]
    parts.append(text[offset:])
    return "".join(parts), findings
