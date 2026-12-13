"""Rule-based profile extractor: IELTS band, GPA/percentage, destination country, budget.

All four extractors work on the raw message (lower-cased) so numbers and
currency symbols survive. Each returns a canonical string or None:

* ielts_band  -> "6.5"            (overall band; target bands like "need 7" are ignored)
* gpa         -> "3.20" or "78%"  (CGPA on a 4/5 scale, or a percentage)
* country     -> "UK", "Canada"   (first destination mentioned; cities are not mapped)
* budget      -> "2000000 PKR"    (amount + currency; fee/payment amounts are ignored)
"""
from __future__ import annotations

import difflib
import re
import unicodedata

# ----------------------------------------------------------------------------
# Country lexicon (canonical -> aliases, demonyms, common typos)
# ----------------------------------------------------------------------------
COUNTRY_ALIASES: dict[str, list[str]] = {
    "UK": ["uk", "u.k", "u.k.", "united kingdom", "england", "britain", "great britain", "british",
           "scotland", "wales", "englnd", "inglend", "england's"],
    "USA": ["usa", "u.s.a", "u.s", "united states", "america", "amreeka", "amrica", "american",
            "the states", "states"],
    "Canada": ["canada", "kanada", "cnada", "canda", "canadian", "candaa"],
    "Australia": ["australia", "aus", "austrlia", "australiya", "australian", "aussie", "austraila"],
    "Germany": ["germany", "germani", "jarmany", "deutschland", "germny"],
    "Ireland": ["ireland", "ierland", "irish", "irland", "ireland's"],
    "New Zealand": ["new zealand", "nz", "newzealand", "new zeland"],
    "Malaysia": ["malaysia", "malaisia", "malaysian", "malysia"],
    "Turkey": ["turkey", "turkiye", "türkiye", "turkish"],
    "Italy": ["italy", "itly", "italian", "itali"],
    "France": ["france", "french", "frans"],
    "Sweden": ["sweden", "swedish", "swedan"],
    "Hungary": ["hungary", "hungarian", "hungry"],
    "Cyprus": ["cyprus", "north cyprus", "cyprys"],
    "Netherlands": ["netherlands", "holland", "dutch", "the netherlands", "netherland"],
    "China": ["china", "cheen", "chinese"],
    "Finland": ["finland", "finnish"],
    "South Korea": ["south korea", "korea", "korean"],
    "Japan": ["japan", "japani"],
    "UAE": ["uae", "united arab emirates"],
    "Kyrgyzstan": ["kyrgyzstan", "kirgizstan"],
    "Poland": ["poland"],
    "Spain": ["spain"],
    "Denmark": ["denmark"],
    "Norway": ["norway"],
    "Belgium": ["belgium"],
    "Austria": ["austria"],
    "Singapore": ["singapore"],
}
# words that look like aliases but usually are not destinations in context
_AMBIGUOUS = {"states", "french", "korean", "chinese", "american", "british"}
_ALIAS_TO_COUNTRY = {a: c for c, aliases in COUNTRY_ALIASES.items() for a in aliases}
_ALIAS_RE = re.compile(
    r"(?<![a-z])(" + "|".join(sorted((re.escape(a) for a in _ALIAS_TO_COUNTRY), key=len, reverse=True)) + r")(?![a-z])"
)
# lower-case "us" is only a country after a preposition / before a visa-type word
_US_RE = re.compile(r"(?:(?<=\bin )|(?<=\bto )|(?<=\bfor )|(?<=\bthe )|(?<=\bmy )|(?<=\bfrom ))us(?=\s+(?:visa|student|universit|embassy|mein|me|ka|ki|ke|for|or|\?|$))|\bus(?=\s+(?:visa|embassy|universit))")
_FUZZY_TARGETS = sorted(a for a in _ALIAS_TO_COUNTRY if " " not in a and len(a) >= 5 and a not in {"states", "hungry"})

# ----------------------------------------------------------------------------
# Shared number helpers
# ----------------------------------------------------------------------------
_NUM = r"(\d{1,2}(?:\.\d{1,2})?)"
_TARGET_AFTER = re.compile(r"^\W{0,3}(?:\w+\W+){0,1}?(chahiye|chahye|chaiye|needed|required|requirement|zaroori)\b")
_TARGET_BEFORE = re.compile(r"\b(need|needs|require|requires|want|wants|wanted|target|minimum|min|least|less than|atleast)\W+(?:(?!my\b|mera\b|meri\b)\w+\W+){0,2}$")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return text.replace("\u2013", "-").replace("\u2014", "-")


def _fmt_band(v: float) -> str:
    return "%.1f" % v


# ----------------------------------------------------------------------------
# IELTS
# ----------------------------------------------------------------------------
_IELTS_KW = r"(?:ielts|ilets|aielts|ilts|ielt|band|bands)"
_OVERALL_AFTER = re.compile(r"\boverall\W{0,3}(?:band\W{0,2}|score\W{0,2}|of\W{0,2}|is\W{0,2})?" + _NUM + r"(?![\d%/]|\.\d)")
_KW_THEN_NUM = re.compile(_IELTS_KW + r"(?:\W+(?:academic|general|ukvi|score|result|overall|band|bands|mein|me|main|is|of|=|:)){0,3}\W{0,3}" + _NUM + r"(?![\d%/]|\.\d)(?!\s*(?:cgpa|gpa|cg)\b)")
_NUM_THEN_KW = re.compile(r"(?<![\d.])" + _NUM + r"(?![\d%/]|\.\d)\s*(?:\w+\s+){0,2}?" + _IELTS_KW + r"\b")
_NUM_OVERALL = re.compile(r"(?<![\d.])" + _NUM + r"\s+overall\b")
_NO_IELTS = re.compile(r"(no|without|bina|not|haven'?t|nahi|nai)\W+(\w+\W+)?(ielts|english test)|ielts\W+(\w+\W+)?(nahi|nai|not|abhi nahi)")


def _valid_band(v: float) -> bool:
    return 1.0 <= v <= 9.0 and (v * 2).is_integer()


def _is_target(text: str, start: int, end: int) -> bool:
    return bool(_TARGET_BEFORE.search(text[max(0, start - 30):start]) or _TARGET_AFTER.search(text[end:end + 25]))


def extract_ielts(text: str) -> str | None:
    """Return the student's overall IELTS band (e.g. "6.5") or None."""
    t = _norm(text)
    for rx in (_OVERALL_AFTER, _KW_THEN_NUM, _NUM_THEN_KW, _NUM_OVERALL):
        for m in rx.finditer(t):
            v = float(m.group(1))
            if not _valid_band(v) or _is_target(t, m.start(1), m.end(1)):
                continue
            if re.search(_GPA_KW + r"\W{0,3}$", t[max(0, m.start(1) - 10):m.start(1)]):
                continue  # "cgpa 3.5" is a GPA, not a band
            if _NO_IELTS.search(t[max(0, m.start() - 25):m.end() + 5]):
                continue
            if rx is _NUM_OVERALL and not re.search(_IELTS_KW, t):
                continue
            if rx is _OVERALL_AFTER and not re.search(_IELTS_KW + r"|listening|reading|writing|speaking", t):
                continue
            return _fmt_band(v)
    return None


# ----------------------------------------------------------------------------
# GPA / percentage
# ----------------------------------------------------------------------------
_GPA_KW = r"(?:cgpa|gpa|cg|c\.g\.p\.a|grade point)"
_GPA_KW_NUM = re.compile(_GPA_KW + r"\b(?:\W+(?:is|of|hai|was|mera|my|=|:)){0,2}\W{0,3}(\d(?:\.\d{1,2})?)(?:\s*/\s*([45])(?:\.0)?)?(?![\d%])")
_NUM_GPA_KW = re.compile(r"(?<![\d.])(\d(?:\.\d{1,2})?)(?:\s*/\s*([45])(?:\.0+)?)?\s*(?:\w+\s+){0,1}?" + _GPA_KW + r"\b")
_SLASH4 = re.compile(r"(?<![\d.])(\d\.\d{1,2})\s*/\s*(4|5)(?:\.0+)?(?![\d])")
_OUT_OF = re.compile(r"(?<![\d.])(\d\.\d{1,2})\s+out of\s+(4|5)\b")
_PCT = re.compile(r"(?<![\d.])(\d{2}(?:\.\d)?)\s*(%|percent\b|percentage\b)")
_PCT_KW_NUM = re.compile(r"\b(?:percentage|marks|aggregate)\W{1,3}(\d{2})(?:\s*%)?(?![\d.])")
_PCT_BLOCK = re.compile(r"\b(scholarship|discount|off|refund|tax|ratio|success|fee|fees|waiver)\b")


def extract_gpa(text: str) -> str | None:
    """Return CGPA as "3.20" (4/5 scale) or academic percentage as "78%", else None."""
    t = _norm(text)
    cands: list[tuple[int, str]] = []
    for rx in (_GPA_KW_NUM, _NUM_GPA_KW, _SLASH4, _OUT_OF):
        for m in rx.finditer(t):
            v = float(m.group(1))
            scale = float(m.group(2)) if m.lastindex and m.lastindex >= 2 and m.group(2) else 4.0
            if 1.0 <= v <= scale and v <= 5.0:
                # a value right next to an IELTS keyword is a band, not a GPA
                near = t[max(0, m.start() - 12):m.start()]
                if _valid_band(v) and re.search(r"(ielts|band)\W*$", near):
                    continue
                cands.append((m.start(), "%.2f" % v))
    for rx in (_PCT, _PCT_KW_NUM):
        for m in rx.finditer(t):
            v = float(m.group(1))
            window = t[max(0, m.start() - 25):m.end() + 20]
            if 33 <= v <= 100 and not _PCT_BLOCK.search(window):
                cands.append((m.start(), "%d%%" % round(v)))
    if not cands:
        return None
    return sorted(cands)[0][1]


# ----------------------------------------------------------------------------
# Country
# ----------------------------------------------------------------------------
def extract_country(text: str) -> str | None:
    """Return the first destination country mentioned (canonical name) or None."""
    raw = unicodedata.normalize("NFKC", text or "")
    t = raw.lower()
    hits: list[tuple[int, str]] = []
    for m in _ALIAS_RE.finditer(t):
        alias = m.group(1)
        if alias in _AMBIGUOUS:
            after = t[m.end():m.end() + 25]
            if not re.search(r"^\W*(study|student|visa|universit|permit|embassy|college)", after):
                continue
        if re.match(r"\s*dollar", t[m.end():]):  # "canadian dollars" is a currency, not a destination
            continue
        hits.append((m.start(), _ALIAS_TO_COUNTRY[alias]))
    for m in re.finditer(r"\bUS\b", raw):  # upper-case US is the country
        hits.append((m.start(), "USA"))
    for m in _US_RE.finditer(t):
        hits.append((m.start(), "USA"))
    if not hits:  # fuzzy match for unseen typos, e.g. "austraila", "germnay"
        for m in re.finditer(r"[a-z]{6,}", t):
            word = m.group(0)
            if word in _ALIAS_TO_COUNTRY:  # exact aliases were already handled above
                continue
            match = difflib.get_close_matches(word, _FUZZY_TARGETS, n=1, cutoff=0.86)
            if match and match[0][0] == word[0]:
                hits.append((m.start(), _ALIAS_TO_COUNTRY[match[0]]))
                break
    return sorted(hits)[0][1] if hits else None


# ----------------------------------------------------------------------------
# Budget
# ----------------------------------------------------------------------------
_CUR_PREFIX = {"$": "USD", "usd": "USD", "£": "GBP", "gbp": "GBP", "€": "EUR", "eur": "EUR",
               "cad": "CAD", "aud": "AUD", "pkr": "PKR", "rs": "PKR", "rs.": "PKR"}
_CUR_SUFFIX = {"dollars": "USD", "dollar": "USD", "usd": "USD", "pounds": "GBP", "pound": "GBP",
               "gbp": "GBP", "euros": "EUR", "euro": "EUR", "eur": "EUR", "cad": "CAD",
               "canadian dollars": "CAD", "aud": "AUD", "aussie dollars": "AUD",
               "australian dollars": "AUD", "pkr": "PKR", "rupees": "PKR", "rupay": "PKR",
               "rupaye": "PKR", "rupee": "PKR", "rs": "PKR"}
_UNITS = {"lakah": 1e5, "lahks": 1e5, "lahk": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "laakh": 1e5, "lakh's": 1e5,
          "crore": 1e7, "crores": 1e7, "cr": 1e7, "karor": 1e7, "k": 1e3, "thousand": 1e3,
          "hazar": 1e3, "hazaar": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6}
_MONEY_RE = re.compile(
    r"(?P<pre>\$|£|€|usd|gbp|eur|cad|aud|pkr|rs\.?)?\s?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\s?"
    r"(?P<unit>lakhs|lakh's|lakh|lakah|lahks|lahk|lacs|lac|laakh|crores|crore|karor|cr|thousand|hazaar|hazar|million|mn|k|m)?"
    r"(?![a-z0-9])\s?"
    r"(?P<suf>canadian dollars|aussie dollars|australian dollars|dollars|dollar|pounds|pound|euros|euro|usd|gbp|eur|cad|aud|pkr|rupees|rupee|rupaye|rupay|rs)?(?![a-z])"
)
_BUDGET_CUE = re.compile(r"(budget|budegt|bugdet|afford|spend|spending|kharch|kharcha|up ?to|upto|under|within|max|maximum|not more than|range|funds|saved|savings|qareeb|approx|around|tak\b)")
_BUDGET_AFTER = re.compile(r"^\W{0,3}(?:(?:ka|ki|ke|tak)\s+)?(?:tak\b|budget|max\b|maximum|qareeb|approx|per year|per annum|total)")
_FEE_CUE = re.compile(r"(paid|pay\b|fee|fees|refund|installment|qist|advance|transfer|charged|charge|receipt|deposit|jama|bhej|remaining|baqi|baaki|invoice|deduct|tid\b|easypaisa|jazzcash|account|slip|challan|voucher)")


def _parse_money(m: re.Match) -> tuple[float, str] | None:
    pre, num, unit, suf = m.group("pre"), m.group("num"), m.group("unit"), m.group("suf")
    if not (pre or unit or suf):
        return None
    if unit in {"m", "k", "mn"} and not (pre or suf) and unit != "k":
        return None
    try:
        value = float(num.replace(",", ""))
    except ValueError:
        return None
    if unit:
        value *= _UNITS[unit]
    cur = _CUR_PREFIX.get(pre.strip() if pre else "", None) or _CUR_SUFFIX.get(suf or "", None) or "PKR"
    if cur == "PKR" and not unit and value < 50_000:
        return None
    if cur != "PKR" and value < 1000:
        return None
    return value, cur


def extract_budget(text: str) -> str | None:
    """Return the study budget as "AMOUNT CUR" (e.g. "2500000 PKR") or None.

    Amounts in fee/payment context (paid, refund, installment...) are not a budget.
    """
    t = _norm(text)
    for m in _MONEY_RE.finditer(t):
        parsed = _parse_money(m)
        if not parsed:
            continue
        value, cur = parsed
        before, after = t[max(0, m.start() - 45):m.start()], t[m.end():m.end() + 30]
        has_budget_cue = bool(_BUDGET_CUE.search(before) or _BUDGET_AFTER.search(after))
        has_fee_cue = bool(_FEE_CUE.search(before[-30:]) or _FEE_CUE.search(after[:20]))
        strong_unit = bool(m.group("unit") in {"lakah", "lahks", "lahk", "lakh", "lakhs", "lac", "lacs", "laakh", "crore", "cr", "karor", "crores"})
        if has_budget_cue or (strong_unit and not has_fee_cue):
            return f"{int(round(value))} {cur}"
    return None


def extract_profile(text: str) -> dict[str, str | None]:
    """Run all four extractors and return a dict keyed by field name."""
    return {
        "ielts_band": extract_ielts(text),
        "gpa": extract_gpa(text),
        "country": extract_country(text),
        "budget": extract_budget(text),
    }


def format_budget(budget: str | None) -> str | None:
    """Human-friendly display, e.g. "2000000 PKR" -> "PKR 2,000,000"."""
    if not budget:
        return None
    amount, cur = budget.split()
    return f"{cur} {int(amount):,}"
