"""Intent -> routed agent mapping.

The proposal defines 6 intents but names 4 specialist agents
(Study / Visa / IELTS / Documentation). The two remaining intents are routed
to existing human desks so that every message has exactly one owner:

| Intent        | Routed agent                    | Why                                   |
|---------------|---------------------------------|---------------------------------------|
| Study         | Study Admissions Agent          | course/university/scholarship advice  |
| Visa          | Visa Counsellor Agent           | visa files, embassy, biometrics       |
| IELTS         | IELTS Prep Agent                | English tests, classes, bands         |
| Documents     | Documentation Agent             | SOP/LOR/transcripts/attestation       |
| Fees/Payment  | Finance / Fee Desk              | money handling needs accounts staff   |
| Branch/Other  | Front Desk / General Support    | timings, branches, complaints, misc   |

Low-confidence predictions keep their routed agent but are flagged for a
human to confirm (see pipeline.py).
"""
from __future__ import annotations

from .config import ROUTING_MAP

FALLBACK_AGENT = "Front Desk / General Support"


def route(intent: str | None) -> str:
    """Return the agent responsible for an intent (front desk for unknown/None)."""
    if intent is None:
        return FALLBACK_AGENT
    return ROUTING_MAP.get(intent, FALLBACK_AGENT)
