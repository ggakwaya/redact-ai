"""Built-in deterministic regex presets for common sensitive fields in tax & financial PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PresetPattern:
    id: str
    label: str
    description: str
    pattern: re.Pattern[str]
    group: int = 0  # regex group to redact (0 = full match, >0 = capture group only)


def validate_canadian_sin_luhn(digits: str) -> bool:
    """Validate a 9-digit Canadian SIN / NAS using the standard Luhn checksum."""
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 9 or clean[0] in ("0", "8"):
        return False
    total = 0
    for idx, ch in enumerate(clean):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


PRESETS: dict[str, PresetPattern] = {
    "ssn_nas": PresetPattern(
        id="ssn_nas",
        label="SSN / Canadian NAS (SIN)",
        description="9-digit US Social Security Numbers (XXX-XX-XXXX) and Canadian NAS/SIN (XXX-XXX-XXX or XXX XXX XXX).",
        pattern=re.compile(
            r"\b(?:"
            r"(?!000|666|9\d\d)\d{3}[-\s](?!00)\d{2}[-\s](?!0000)\d{4}"  # US SSN
            r"|"
            r"[1-79]\d{2}[-\s]\d{3}[-\s]\d{3}"  # Formatted Canadian SIN / NAS
            r")\b"
        ),
    ),
    "ssn_nas_strict_9": PresetPattern(
        id="ssn_nas_strict_9",
        label="Unformatted 9-digit NAS/SIN (Luhn-checked)",
        description="Contiguous 9-digit Canadian SIN/NAS numbers validated by Luhn checksum.",
        pattern=re.compile(r"\b([1-79]\d{8})\b"),
    ),
    "tax_id": PresetPattern(
        id="tax_id",
        label="Employer / Business Tax IDs (EIN / BN / NEQ)",
        description="US EIN (XX-XXXXXXX), CRA Business Number (9 digits + RP/RC/RT0001), or Quebec NEQ (10 digits starting with 11/22/33/88).",
        pattern=re.compile(
            r"\b(?:"
            r"\d{2}-\d{7}"  # US EIN
            r"|"
            r"\d{9}\s?(?:RC|RP|RT|RZ|RM)\s?\d{4}"  # CRA Business Number
            r"|"
            r"(?:11|22|33|88)\d{8}"  # Quebec NEQ
            r")\b"
        ),
    ),
    "email": PresetPattern(
        id="email",
        label="Email Addresses",
        description="Standard email addresses.",
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    "phone": PresetPattern(
        id="phone",
        label="Phone Numbers",
        description="North American and international phone numbers.",
        pattern=re.compile(
            r"(?:(?:\+?1[\s.-]?)?\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}|\b(?:\+?1[\s.-])?\d{3}[\s.-]\d{3}[\s.-]\d{4}\b)"
        ),
    ),
    "postal_zip": PresetPattern(
        id="postal_zip",
        label="Canadian Postal Codes & US ZIPs",
        description="Canadian postal codes (A1A 1A1) and US ZIP+4 codes.",
        pattern=re.compile(
            r"\b(?:[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][ -]?\d[ABCEGHJ-NPRSTV-Z]\d|\d{5}-\d{4})\b",
            re.IGNORECASE,
        ),
    ),
    "bank_transit": PresetPattern(
        id="bank_transit",
        label="Bank / Transit / Routing Numbers",
        description="Canadian transit-account patterns (XXXXX-XXXXXXX or XXX-XXXXX-XXXXXXX) and IBANs.",
        pattern=re.compile(
            r"\b(?:\d{5}-\d{3}-\d{7,12}|\d{5}-\d{7,12}|[A-Z]{2}\d{2}[A-Z0-9]{11,30})\b"
        ),
    ),
    "dob_dates": PresetPattern(
        id="dob_dates",
        label="ISO / Slash Dates",
        description="Dates in YYYY-MM-DD, DD/MM/YYYY, or MM/DD/YYYY format.",
        pattern=re.compile(
            r"\b(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})\b"
        ),
    ),
}


def find_preset_matches(text: str, preset_ids: list[str]) -> list[tuple[str, str]]:
    """Return deduplicated (category_label, exact_substring) matches found in text."""
    seen: set[tuple[str, str]] = set()
    results: list[tuple[str, str]] = []

    for pid in preset_ids:
        preset = PRESETS.get(pid)
        if not preset:
            continue
        for match in preset.pattern.finditer(text):
            val = match.group(preset.group).strip()
            if not val:
                continue
            if pid == "ssn_nas_strict_9" and not validate_canadian_sin_luhn(val):
                continue
            key = (preset.label, val)
            if key not in seen:
                seen.add(key)
                results.append(key)

    return results
