from src.baselines import KeywordRouterBaseline, MajorityClassBaseline
from src.config import INTENTS, ROUTING_MAP
from src.routing import FALLBACK_AGENT, route


def test_majority_baseline_predicts_most_common():
    m = MajorityClassBaseline().fit(["a", "b", "c"], ["Visa", "Visa", "Study"])
    assert m.predict(["x", "y"]) == ["Visa", "Visa"]


def test_keyword_router_examples():
    kw = KeywordRouterBaseline()
    assert kw.predict_one("mera visa reject ho gaya") == "Visa"
    assert kw.predict_one("ielts classes kab hain") == "IELTS"
    assert kw.predict_one("fees kitni hai, installment?") == "Fees/Payment"
    assert kw.predict_one("SOP likhwani hai") == "Documents"
    assert kw.predict_one("admission chahiye masters") == "Study"
    assert kw.predict_one("office timings?") == "Branch/Other"


def test_keyword_router_defaults_to_front_desk():
    assert KeywordRouterBaseline().predict_one("asdf qwer") == "Branch/Other"


def test_every_intent_has_a_route():
    assert set(ROUTING_MAP) == set(INTENTS)
    assert route("Fees/Payment") == "Finance / Fee Desk"
    assert route("Branch/Other") == "Front Desk / General Support"
    assert route("Documents") == "Documentation Agent"


def test_unknown_intent_goes_to_front_desk():
    assert route(None) == FALLBACK_AGENT
    assert route("Something else") == FALLBACK_AGENT
