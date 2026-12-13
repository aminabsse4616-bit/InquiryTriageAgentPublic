"""End-to-end Inquiry Triage Agent: validate -> normalise -> classify -> flag -> route -> extract.

Usage:
    from src.pipeline import InquiryTriageAgent
    agent = InquiryTriageAgent()
    record = agent.triage("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh")
"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache

import joblib

from .config import CONFIDENCE_THRESHOLD, MAX_MESSAGE_CHARS, METADATA_PATH, MIN_ALPHA_CHARS, MODEL_PATH
from .extractor import extract_profile, format_budget
from .preprocess import normalize_roman_urdu
from .routing import FALLBACK_AGENT, route


@lru_cache(maxsize=1)
def _load_model(path: str = str(MODEL_PATH)):
    """Load the saved scikit-learn pipeline once per process (no retraining at start-up)."""
    return joblib.load(path)


def validate_message(text) -> tuple[str | None, str | None, list[str]]:
    """Check raw input. Returns (clean_text_or_None, error_reason_or_None, warnings)."""
    warnings: list[str] = []
    if text is None or not isinstance(text, str):
        return None, "Input is not text.", warnings
    text = text.strip()
    if not text:
        return None, "Message is empty.", warnings
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[:MAX_MESSAGE_CHARS]
        warnings.append(f"Message was longer than {MAX_MESSAGE_CHARS} characters and was truncated.")
    letters = re.findall(r"[A-Za-z]", text)
    if len(letters) < MIN_ALPHA_CHARS:
        return None, "Message has no readable words (only numbers, symbols or emojis).", warnings
    words = re.findall(r"[A-Za-z]{2,}", text)
    vowelless = [w for w in words if len(w) >= 6 and not re.search(r"[aeiouyAEIOUY]", w)]
    if words and len(vowelless) / len(words) > 0.5:
        return None, "Message looks like random characters (gibberish).", warnings
    if re.search(r"[\u0600-\u06FF]", text):
        warnings.append("Urdu script detected; the model is trained on Roman Urdu/English, so confidence may be low.")
    return text, None, warnings


class InquiryTriageAgent:
    """Perceive a message, decide the intent/route, act by extracting a profile record."""

    def __init__(self, model_path=MODEL_PATH, threshold: float = CONFIDENCE_THRESHOLD):
        self.model = _load_model(str(model_path))
        self.threshold = threshold
        self.classes = list(self.model.classes_)
        try:
            self.metadata = json.loads(METADATA_PATH.read_text())
        except (OSError, ValueError):
            self.metadata = {}

    def predict_proba(self, text: str) -> dict[str, float]:
        """Return {intent: probability} for one message."""
        probs = self.model.predict_proba([text])[0]
        return {c: float(p) for c, p in zip(self.classes, probs)}

    def triage(self, text, message_id: str | None = None) -> dict:
        """Run the full agent and return a JSON-serialisable record."""
        t0 = time.perf_counter()
        record = {
            "message_id": message_id or f"msg-{uuid.uuid4().hex[:8]}",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "input_text": text if isinstance(text, str) else None,
            "model_version": self.metadata.get("model_version", "unknown"),
        }
        clean, error, warnings = validate_message(text)
        if error:
            record.update({
                "status": "invalid_input", "error": error, "intent": None, "confidence": 0.0,
                "probabilities": {}, "needs_human_review": True,
                "review_reason": f"Invalid input: {error}", "routed_agent": FALLBACK_AGENT,
                "profile": {"ielts_band": None, "gpa": None, "destination_country": None,
                            "budget": None, "budget_display": None},
                "warnings": warnings,
            })
        else:
            probs = self.predict_proba(clean)
            intent = max(probs, key=probs.get)
            confidence = probs[intent]
            needs_review = confidence < self.threshold
            profile = extract_profile(clean)
            record.update({
                "status": "ok",
                "normalized_text": normalize_roman_urdu(clean),
                "intent": intent,
                "confidence": round(confidence, 4),
                "probabilities": {k: round(v, 4) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])},
                "needs_human_review": needs_review,
                "review_reason": (f"Confidence {confidence:.2f} is below the {self.threshold:.2f} threshold."
                                  if needs_review else None),
                "routed_agent": route(intent),
                "profile": {"ielts_band": profile["ielts_band"], "gpa": profile["gpa"],
                            "destination_country": profile["country"], "budget": profile["budget"],
                            "budget_display": format_budget(profile["budget"])},
                "warnings": warnings,
            })
        record["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return record

    def triage_batch(self, texts, ids=None) -> list[dict]:
        """Triage many messages (used by the batch CSV tab)."""
        ids = ids or [None] * len(texts)
        return [self.triage(t, i) for t, i in zip(texts, ids)]


def flatten_record(rec: dict) -> dict:
    """Flatten a record into one CSV row."""
    prof = rec.get("profile", {})
    return {
        "message_id": rec.get("message_id"), "input_text": rec.get("input_text"), "status": rec.get("status"),
        "intent": rec.get("intent"), "confidence": rec.get("confidence"),
        "needs_human_review": rec.get("needs_human_review"), "routed_agent": rec.get("routed_agent"),
        "ielts_band": prof.get("ielts_band"), "gpa": prof.get("gpa"),
        "destination_country": prof.get("destination_country"), "budget": prof.get("budget"),
        "review_reason": rec.get("review_reason") or rec.get("error"), "latency_ms": rec.get("latency_ms"),
    }
