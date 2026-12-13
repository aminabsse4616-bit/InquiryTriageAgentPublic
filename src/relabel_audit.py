"""10% re-label consistency audit (proposal: "re-label a 10% random sample").

* build_sample() draws a stratified 10% sample (10 per intent = 60 messages, seed 42)
  and writes data/relabel_audit_sample.csv with the ORIGINAL label hidden from the
  annotator column.
* agreement() reports exact agreement and Cohen's kappa for any filled column.

Columns in the CSV:
  relabel_pass2           second annotation pass (blind to the original label)
  relabel_student_pass    left empty for the student's own re-label after a few days
Run:  python -m src.relabel_audit
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .config import RELABEL_PATH, REPORTS_DIR, SEED
from .data_utils import load_dataset

SAMPLE_PER_CLASS = 10


def build_sample() -> pd.DataFrame:
    """Stratified 10% sample, shuffled so classes are not grouped together."""
    df = load_dataset()
    smp = df.groupby("intent", group_keys=False).sample(n=SAMPLE_PER_CLASS, random_state=SEED)
    return smp.sample(frac=1, random_state=7).reset_index(drop=True)


def agreement(audit: pd.DataFrame, column: str) -> dict | None:
    """Exact agreement % and Cohen's kappa between original labels and one re-label column."""
    filled = audit[audit[column].fillna("").astype(str).str.len() > 0]
    if filled.empty:
        return None
    y1, y2 = filled["original_intent"].tolist(), filled[column].tolist()
    disagreements = filled[filled["original_intent"] != filled[column]][["id", "message", "original_intent", column]]
    return {"n": len(filled),
            "exact_agreement": round(sum(a == b for a, b in zip(y1, y2)) / len(y1), 4),
            "cohens_kappa": round(float(cohen_kappa_score(y1, y2)), 4),
            "disagreements": disagreements.to_dict(orient="records")}


def main() -> dict:
    audit = pd.read_csv(RELABEL_PATH, dtype=str, keep_default_na=False)
    results = {col: agreement(audit, col) for col in ("relabel_pass2", "relabel_student_pass")}
    (REPORTS_DIR / "relabel_audit_results.json").write_text(json.dumps(results, indent=2))
    for col, r in results.items():
        print(col, "->", "not filled yet" if r is None else f"agreement={r['exact_agreement']:.1%} kappa={r['cohens_kappa']:.3f} (n={r['n']})")
    return results


if __name__ == "__main__":
    main()
