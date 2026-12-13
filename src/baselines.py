"""Baselines: majority class and a keyword-rule router.

The keyword router imitates the manual front-desk process: staff scan a
message for tell-tale words ("visa", "ielts", "fee", ...) and forward it.
"""
from __future__ import annotations

from collections import Counter

from .preprocess import normalize_roman_urdu

# keyword -> weight, per intent (checked on normalised text)
KEYWORD_RULES: dict[str, dict[str, float]] = {
    "Visa": {"visa": 3, "embassy": 3, "biometric": 3, "biometrics": 3, "vfs": 3, "cas": 2,
             "refused": 2, "refuse": 2, "reject": 2, "rejected": 2, "permit": 2, "dependent": 2,
             "spouse": 2, "passport": 1, "interview": 1},
    "IELTS": {"ielts": 3, "pte": 3, "duolingo": 3, "band": 2, "bands": 2, "mock": 2,
              "speaking": 2, "listening": 2, "writing": 1, "reading": 1, "coaching": 1, "toefl": 3},
    "Documents": {"documents": 3, "sop": 3, "lor": 3, "transcript": 3, "attestation": 3,
                  "hec": 2, "ibcc": 3, "cv": 2, "certificate": 2, "recommendation": 2,
                  "degree": 1, "passport": 1, "copy": 1, "scan": 2, "statement": 1, "mofa": 3},
    "Fees/Payment": {"fee": 3, "payment": 3, "refund": 3, "installment": 3, "paid": 3,
                     "charges": 3, "jazzcash": 3, "easypaisa": 3, "receipt": 3, "account": 1,
                     "transfer": 2, "invoice": 3, "deposit": 2, "challan": 3, "discount": 2,
                     "paise": 2, "charged": 3},
    "Study": {"admission": 3, "university": 2, "masters": 2, "bachelors": 2, "scholarship": 3,
              "intake": 3, "course": 2, "program": 2, "programs": 2, "study": 1, "phd": 2,
              "mba": 2, "bba": 2, "ms": 1, "apply": 1, "foundation": 2},
    "Branch/Other": {"office": 3, "branch": 3, "timings": 3, "address": 3, "complaint": 3,
                     "job": 2, "seminar": 3, "location": 3, "call": 1, "thanks": 2,
                     "counsellor": 1, "number": 1, "open": 1},
}
# order used to break ties (most specific desks first)
TIE_BREAK_ORDER = ["Visa", "IELTS", "Documents", "Fees/Payment", "Study", "Branch/Other"]
DEFAULT_INTENT = "Branch/Other"


class MajorityClassBaseline:
    """Always predicts the most frequent training label."""

    def fit(self, X, y):
        self.majority_ = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X):
        return [self.majority_ for _ in X]


class KeywordRouterBaseline:
    """Weighted keyword voting; ties go to the more specific desk; no hit -> Branch/Other."""

    def fit(self, X=None, y=None):  # rules are hand-written; nothing is learned
        return self

    def score(self, text: str) -> dict[str, float]:
        """Return the keyword score of every intent for one message."""
        tokens = normalize_roman_urdu(text).split()
        scores = {intent: 0.0 for intent in TIE_BREAK_ORDER}
        for intent, rules in KEYWORD_RULES.items():
            scores[intent] = sum(rules.get(tok, 0) for tok in tokens)
        return scores

    def predict_one(self, text: str) -> str:
        scores = self.score(text)
        best = max(scores.values())
        if best == 0:
            return DEFAULT_INTENT
        return next(i for i in TIE_BREAK_ORDER if scores[i] == best)

    def predict(self, X):
        return [self.predict_one(t) for t in X]
