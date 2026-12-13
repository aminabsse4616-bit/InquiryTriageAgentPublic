"""Train baselines and models; tune on validation only; save the production model.

Run:  python -m src.train
Order of operations (leak-free, SOP-8.1/8.2):
  1. stratified 70/15/15 split of the raw messages (seed 42) - saved to data/splits.csv
  2. every vectoriser / scaler / classifier is fitted on TRAIN only
  3. hyper-parameters are chosen by VALIDATION macro-F1
  4. the TEST split and the unseen set are not touched here (see evaluate.py)
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from .baselines import KeywordRouterBaseline, MajorityClassBaseline
from .config import (CONFIDENCE_THRESHOLD, EMBEDDING_MODEL_NAME, INTENTS, METADATA_PATH, MODEL_PATH,
                     MODELS_DIR, REPORTS_DIR, SEED, TRAINING_RESULTS_PATH)
from .data_utils import get_splits, load_dataset, load_unseen
from .features import build_embedding_head, build_tfidf_lr, build_tfidf_svm, load_or_compute_embeddings

LR_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
SVM_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
EMB_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
EMB_HEAD_PATH = MODELS_DIR / "embedding_lr_head.joblib"


def scores(y_true, y_pred) -> dict:
    """Accuracy and macro-F1 rounded for reporting."""
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=INTENTS), 4)}


def tune(builder, grid, Xtr, ytr, Xva, yva) -> tuple[float, list[dict]]:
    """Fit one model per hyper-parameter on train and score it on validation."""
    history = []
    for C in grid:
        model = builder(C).fit(Xtr, ytr)
        history.append({"C": C, "train": scores(ytr, model.predict(Xtr)), "val": scores(yva, model.predict(Xva))})
    best = max(history, key=lambda h: (h["val"]["macro_f1"], -h["C"]))  # tie -> simpler (smaller C)
    return best["C"], history


def main() -> dict:
    np.random.seed(SEED)
    df = load_dataset()
    splits = get_splits(df, save=True)
    tr, va = splits["train"], splits["val"]
    Xtr, ytr, Xva, yva = tr["message"].tolist(), tr["intent"].tolist(), va["message"].tolist(), va["intent"].tolist()
    results: dict = {"seed": SEED, "split_sizes": {k: len(v) for k, v in splits.items()}, "models": {}}

    for name, model in [("majority_baseline", MajorityClassBaseline()), ("keyword_router_baseline", KeywordRouterBaseline())]:
        model.fit(Xtr, ytr)
        results["models"][name] = {"train": scores(ytr, model.predict(Xtr)), "val": scores(yva, model.predict(Xva))}

    fitted = {}
    for name, builder, grid in [("tfidf_logreg", build_tfidf_lr, LR_GRID), ("tfidf_linear_svm", build_tfidf_svm, SVM_GRID)]:
        best_C, hist = tune(builder, grid, Xtr, ytr, Xva, yva)
        t0 = time.perf_counter()
        fitted[name] = builder(best_C).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        results["models"][name] = {"best_C": best_C, "grid": hist, "fit_seconds": round(fit_s, 2),
                                   "train": scores(ytr, fitted[name].predict(Xtr)),
                                   "val": scores(yva, fitted[name].predict(Xva))}

    # Model 2: frozen multilingual sentence embeddings + LR head
    try:
        unseen = load_unseen()
        all_ids = df["id"].tolist() + unseen["id"].tolist()
        all_txt = df["message"].tolist() + unseen["message"].tolist()
        load_or_compute_embeddings(all_ids, all_txt)  # fills the cache once
        Etr = load_or_compute_embeddings(tr["id"].tolist(), Xtr)
        Eva = load_or_compute_embeddings(va["id"].tolist(), Xva)
        best_C, hist = tune(build_embedding_head, EMB_GRID, Etr, ytr, Eva, yva)
        head = build_embedding_head(best_C).fit(Etr, ytr)
        joblib.dump(head, EMB_HEAD_PATH)
        results["models"]["embeddings_logreg"] = {"best_C": best_C, "grid": hist, "encoder": EMBEDDING_MODEL_NAME,
                                                   "train": scores(ytr, head.predict(Etr)),
                                                   "val": scores(yva, head.predict(Eva))}
    except Exception as exc:  # encoder unavailable -> report and continue with TF-IDF models
        results["models"]["embeddings_logreg"] = {"error": repr(exc)}

    # Production model = best TF-IDF model on validation (fast, no torch needed on Streamlit Cloud).
    prod_name = max(["tfidf_logreg", "tfidf_linear_svm"],
                    key=lambda n: (results["models"][n]["val"]["macro_f1"], n == "tfidf_logreg"))
    joblib.dump(fitted[prod_name], MODEL_PATH, compress=3)
    results["production_model"] = prod_name

    metadata = {
        "model_name": prod_name,
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "classes": INTENTS,
        "hyperparameters": {"C": results["models"][prod_name]["best_C"],
                            "features": "TF-IDF word 1-2 grams + char_wb 3-5 grams (sublinear tf)",
                            "normalisation": "Roman-Urdu variant lexicon"},
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "seed": SEED,
        "train_size": len(tr),
        "validation": results["models"][prod_name]["val"],
        "train": results["models"][prod_name]["train"],
        "selection_rule": "highest validation macro-F1 among TF-IDF models; embeddings model reported for comparison",
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    MODELS_DIR.mkdir(exist_ok=True)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    REPORTS_DIR.mkdir(exist_ok=True)
    TRAINING_RESULTS_PATH.write_text(json.dumps(results, indent=2))
    for name, r in results["models"].items():
        if "val" in r:
            print(f"{name:26s} train F1={r['train']['macro_f1']:.3f}  val F1={r['val']['macro_f1']:.3f}  C={r.get('best_C', '-')}")
    print("production model:", prod_name)
    return results


if __name__ == "__main__":
    main()
