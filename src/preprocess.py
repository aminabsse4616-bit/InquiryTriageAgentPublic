"""Text cleaning and Roman-Urdu spelling normalisation.

Roman Urdu has no standard spelling ("mujhe", "mujhy", "mjhe"), so a variant
lexicon maps common spellings onto one canonical form before vectorisation.
Numbers, decimal points, "%", "/" and currency symbols are kept because the
entity extractor and some intent cues depend on them.
"""
from __future__ import annotations

import re
import unicodedata

# canonical form -> spelling variants seen in chat messages
_VARIANTS: dict[str, list[str]] = {
    "mujhe": ["mujhy", "mjhe", "mujhay", "mjhy", "mujhe", "mujhko", "mujy"],
    "hai": ["hy", "he", "hae", "hain", "hay", "ha", "hein", "hen"],
    "kya": ["kia", "kiya", "kyaa", "ky"],
    "karna": ["krna", "karnaa", "krnaa"],
    "kar": ["kr", "karo", "kro"],
    "chahiye": ["chahye", "chaiye", "chahiay", "chahie", "chahiey", "chaheye", "chahiyay"],
    "nahi": ["nahin", "nai", "nhi", "ni", "nahee", "nae"],
    "please": ["plz", "pls", "plzz", "pleasee", "plss", "pleas", "plx"],
    "thanks": ["thnx", "thx", "thanx", "thankyou", "shukriya", "jazakallah", "thnks"],
    "kitni": ["kitnee", "kitne", "kitna", "ktni"],
    "fee": ["fees", "fess", "fies", "feez", "fis"],
    "ielts": ["ilets", "aielts", "ilts", "ielt", "itels", "ieltz", "ielst"],
    "visa": ["visaa", "viza", "vsa", "veeza"],
    "lakh": ["lac", "lacs", "lakhs", "laakh", "lakhs", "lacks"],
    "crore": ["karor", "cr", "crores", "karore"],
    "documents": ["docs", "documnts", "documants", "dcuments", "docments", "document", "documentss"],
    "university": ["uni", "univ", "universty", "unversity", "universities", "unis"],
    "admission": ["admision", "addmission", "admissions", "admisn"],
    "scholarship": ["scholarhsip", "scholership", "scolarship"],
    "payment": ["paymnt", "payement", "pymnt"],
    "refund": ["refnd", "refunds"],
    "office": ["ofice", "offce", "offic"],
    "embassy": ["embasy", "embessy", "ambassy"],
    "appointment": ["apointment", "appointmnt", "appoinment"],
    "attestation": ["atestation", "attestaion", "attested", "attest"],
    "transcript": ["transcripts", "transcrpt", "trnscript"],
    "counsellor": ["counselor", "councellor", "councelor"],
    "batayein": ["batain", "batayen", "btaein", "bataen", "bata"],
    "sakta": ["skta", "sakti", "sakte", "sktay", "saktay", "skte"],
    "mein": ["main", "me", "mai", "mien", "mn"],
    "budget": ["budegt", "bugdet", "budjet"],
    "installment": ["installments", "instalment", "qist", "qiston", "qisten"],
}
LEXICON: dict[str, str] = {v: canon for canon, variants in _VARIANTS.items() for v in variants}

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F000-\U0001F2FF\U00002600-\U000026FF\uFE0F]+"
)
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*|[%$£€/]")
_ELONGATION_RE = re.compile(r"([a-z])\1{2,}")


def clean_text(text: str) -> str:
    """Lower-case, strip emojis/URLs/extra whitespace, squeeze letter elongation."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = _ELONGATION_RE.sub(r"\1\1", text)  # "pleaseee" -> "pleasee"
    return re.sub(r"\s+", " ", text).strip()


def normalize_roman_urdu(text: str) -> str:
    """Map Roman-Urdu/English spelling variants to canonical tokens.

    Keeps numeric and currency tokens so downstream features still see them.
    """
    tokens = _TOKEN_RE.findall(clean_text(text))
    return " ".join(LEXICON.get(tok, tok) for tok in tokens)


def preprocess_series(texts) -> list[str]:
    """Vectoriser-friendly wrapper used inside the scikit-learn pipeline."""
    return [normalize_roman_urdu(t) for t in texts]
