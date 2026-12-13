import json
import time

import pandas as pd
import pytest

from src.config import CONFIDENCE_THRESHOLD, INTENTS, MAX_MESSAGE_CHARS, METADATA_PATH, MODEL_PATH
from src.data_utils import get_splits, load_dataset
from src.pipeline import InquiryTriageAgent, flatten_record, validate_message


@pytest.fixture(scope="module")
def agent():
    return InquiryTriageAgent()


def test_model_artifacts_exist():
    assert MODEL_PATH.exists() and METADATA_PATH.exists()
    meta = json.loads(METADATA_PATH.read_text())
    assert meta["classes"] == INTENTS and meta["seed"] == 42


def test_end_to_end_record(agent):
    rec = agent.triage("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh")
    assert rec["status"] == "ok"
    assert rec["intent"] == "Study"
    assert rec["routed_agent"] == "Study Admissions Agent"
    assert rec["profile"]["ielts_band"] == "6.5"
    assert rec["profile"]["destination_country"] == "UK"
    assert rec["profile"]["budget"] == "2000000 PKR"
    assert 0.0 <= rec["confidence"] <= 1.0
    assert abs(sum(rec["probabilities"].values()) - 1.0) < 1e-3
    json.dumps(rec)  # must be JSON-serialisable


@pytest.mark.parametrize("text,intent", [
    ("Canada ka visa reject ho gaya, dobara apply kar sakte hain?", "Visa"),
    ("IELTS ki weekend classes kab se start hain?", "IELTS"),
    ("SOP aur LOR ka format bhej dein", "Documents"),
    ("payment kar di hai 25,000, receipt bhej dein", "Fees/Payment"),
    ("Lahore branch ka address kya hai?", "Branch/Other"),
])
def test_each_intent_routes(agent, text, intent):
    assert agent.triage(text)["intent"] == intent


def test_confidence_flag_matches_threshold(agent):
    for text in ["mera case ka kya bana?", "mujhe UK mein masters karna hai, IELTS 6.5", "ok"]:
        rec = agent.triage(text)
        assert rec["needs_human_review"] == (rec["confidence"] < CONFIDENCE_THRESHOLD)


@pytest.mark.parametrize("text", ["Hi", "mera case ka kya bana?"])  # the second is the app's demo sample
def test_low_confidence_message_is_flagged(agent, text):
    rec = agent.triage(text)
    assert rec["needs_human_review"] is True and rec["review_reason"]


@pytest.mark.parametrize("bad", ["", "    ", None, "🙏🙏🙏", "12345 !!!", "?????", 42])
def test_invalid_inputs_are_handled(agent, bad):
    rec = agent.triage(bad)
    assert rec["status"] == "invalid_input"
    assert rec["intent"] is None and rec["needs_human_review"] is True
    assert rec["routed_agent"] == "Front Desk / General Support"


def test_gibberish_detected():
    _, err, _ = validate_message("xkcdfgh qwrtzpl mnbvcxz")
    assert err is not None


def test_long_message_truncated(agent):
    rec = agent.triage("mujhe visa chahiye " * 200)
    assert rec["status"] == "ok"
    assert any("truncated" in w for w in rec["warnings"])
    assert len(rec["input_text"]) > MAX_MESSAGE_CHARS


def test_urdu_script_warning(agent):
    rec = agent.triage("مجھے ویزا چاہیے visa")
    assert any("Urdu script" in w for w in rec["warnings"])


def test_latency_under_two_seconds(agent):
    msgs = load_dataset()["message"].tolist()[:100]
    t0 = time.perf_counter()
    recs = [agent.triage(m) for m in msgs]
    per_msg = (time.perf_counter() - t0) / len(msgs)
    assert per_msg < 2.0
    assert max(r["latency_ms"] for r in recs) < 2000


def test_batch_and_flatten(agent):
    recs = agent.triage_batch(["visa kab aayega?", ""], ["a", "b"])
    rows = pd.DataFrame([flatten_record(r) for r in recs])
    assert list(rows["message_id"]) == ["a", "b"]
    assert rows.loc[1, "status"] == "invalid_input"


def test_split_is_stratified_and_disjoint():
    s = get_splits()
    ids = [set(s[k]["id"]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    total = sum(len(x) for x in ids)
    assert abs(len(ids[0]) / total - 0.70) < 0.02
    for k in ("train", "val", "test"):
        assert set(s[k]["intent"]) == set(INTENTS)


def test_dataset_schema_and_balance():
    df = load_dataset()
    assert 600 <= len(df) <= 660
    assert df["id"].is_unique and df["message"].is_unique
    counts = df["intent"].value_counts()
    assert set(counts.index) == set(INTENTS) and counts.min() >= 100
    assert set(df["language_style"]) == {"english", "roman_urdu", "mixed"}
