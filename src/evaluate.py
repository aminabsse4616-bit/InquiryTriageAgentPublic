"""Final single-pass evaluation on the held-out TEST split and the UNSEEN set.

Run:  python -m src.evaluate      (after python -m src.train)
Writes reports/evaluation_summary.json, reports/error_analysis.csv and reports/figures/*.png
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score)

from .baselines import KEYWORD_RULES, KeywordRouterBaseline, MajorityClassBaseline  # noqa: E402
from .config import (CONFIDENCE_THRESHOLD, ENTITY_FIELDS, EVAL_SUMMARY_PATH, FIGURES_DIR, INTENTS,  # noqa: E402
                     MODEL_PATH, MODELS_DIR, REPORTS_DIR, SEED, TRAINING_RESULTS_PATH)
from .data_utils import get_splits, load_dataset, load_unseen  # noqa: E402
from .extractor import extract_profile  # noqa: E402
from .pipeline import InquiryTriageAgent  # noqa: E402
from .preprocess import normalize_roman_urdu  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
MODEL_LABELS = {"majority_baseline": "Majority class", "keyword_router_baseline": "Keyword router",
                "tfidf_logreg": "TF-IDF + LogReg", "tfidf_linear_svm": "TF-IDF + Linear SVM",
                "embeddings_logreg": "MiniLM embeddings + LogReg",
                "tfidf_embeddings_softvote": "Soft-vote (exploratory)"}


def metric_block(y_true, y_pred) -> dict:
    """Accuracy, macro-F1 and weighted-F1."""
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=INTENTS, zero_division=0), 4),
            "weighted_f1": round(f1_score(y_true, y_pred, average="weighted", labels=INTENTS, zero_division=0), 4)}


def per_class(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=INTENTS, output_dict=True, zero_division=0)
    return {c: {k: round(rep[c][k], 4) for k in ("precision", "recall", "f1-score", "support")} for c in INTENTS}


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=INTENTS)
    fig, ax = plt.subplots(figsize=(7, 5.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=INTENTS, yticklabels=INTENTS, cbar=False, ax=ax)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title(title)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm.tolist()


def extraction_scores(df: pd.DataFrame) -> dict:
    """Field-level exact match (all rows) plus accuracy on rows where the field is present."""
    preds = [extract_profile(m) for m in df["message"]]
    out = {}
    for f in ENTITY_FIELDS:
        gold = [g if g else None for g in df[f]]
        pred = [p[f] for p in preds]
        correct = [g == p for g, p in zip(gold, pred)]
        present = [(g, p) for g, p in zip(gold, pred) if g is not None]
        predicted = [(g, p) for g, p in zip(gold, pred) if p is not None]
        out[f] = {"exact_match_all_rows": round(float(np.mean(correct)), 4),
                  "accuracy_when_present": round(float(np.mean([g == p for g, p in present])), 4) if present else None,
                  "precision_when_predicted": round(float(np.mean([g == p for g, p in predicted])), 4) if predicted else None,
                  "n_present": len(present), "n_rows": len(df)}
    out["overall_exact_match_all_rows"] = round(float(np.mean([out[f]["exact_match_all_rows"] for f in ENTITY_FIELDS])), 4)
    pres = [out[f]["accuracy_when_present"] for f in ENTITY_FIELDS if out[f]["accuracy_when_present"] is not None]
    out["mean_accuracy_when_present"] = round(float(np.mean(pres)), 4)
    return out, preds


def review_analysis(y_true, y_pred, conf, threshold=CONFIDENCE_THRESHOLD) -> dict:
    """How the <0.60 human-review flag changes the front-desk task."""
    y_true, y_pred, conf = np.array(y_true), np.array(y_pred), np.array(conf)
    flagged = conf < threshold
    correct = y_true == y_pred
    n = len(y_true)
    return {
        "threshold": threshold,
        "flag_rate": round(float(flagged.mean()), 4),
        "accuracy_unflagged": round(float(correct[~flagged].mean()), 4) if (~flagged).any() else None,
        "accuracy_flagged": round(float(correct[flagged].mean()), 4) if flagged.any() else None,
        "auto_routed_correct_pct": round(float((correct & ~flagged).sum() / n), 4),
        "sent_to_human_pct": round(float(flagged.sum() / n), 4),
        "silent_misroute_pct": round(float((~correct & ~flagged).sum() / n), 4),
        "errors_caught_by_flag_pct": round(float((~correct & flagged).sum() / max(1, (~correct).sum())), 4),
    }


def categorise_error(text: str, true: str, pred: str, train_vocab: set) -> str:
    """Heuristic first-pass cause label (checked by hand in the report)."""
    words = [t for t in normalize_roman_urdu(text).split() if t.isalpha()]
    oov = [w for w in words if w not in train_vocab]
    pred_kw = sorted({w for w in words if w in KEYWORD_RULES.get(pred, {})})
    true_kw = [w for w in words if w in KEYWORD_RULES.get(true, {})]
    if len(words) <= 3:
        return "Too short / no intent cue"
    if pred_kw:
        return f"Misleading keyword of another intent ({', '.join(pred_kw[:3])})"
    if words and len(oov) / len(words) >= 0.2:
        return "Unseen vocabulary or phrasing"
    if not true_kw:
        return "No typical keyword of the true intent"
    return "Ambiguous or multi-intent request"


def measure_latency(agent: InquiryTriageAgent, texts: list[str]) -> dict:
    agent.triage("warm up")
    times = []
    for t in texts:
        t0 = time.perf_counter()
        agent.triage(t)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {"n_messages": len(times), "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2), "max_ms": round(float(arr.max()), 2),
            "mean_ms": round(float(arr.mean()), 2), "requirement_ms": 2000,
            "meets_requirement": bool(arr.max() < 2000)}, times


def main() -> dict:
    np.random.seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    splits = get_splits(df)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    un = load_unseen()
    training = json.loads(TRAINING_RESULTS_PATH.read_text())
    prod_name = training["production_model"]
    summary: dict = {"seed": SEED, "split_sizes": {"train": len(tr), "val": len(va), "test": len(te), "unseen": len(un)},
                     "production_model": prod_name, "models": {}}

    # ---- predictions of every model on test + unseen (single pass) ----
    from .features import build_tfidf_lr, build_tfidf_svm, load_or_compute_embeddings
    ytr = tr["intent"].tolist()
    models = {"majority_baseline": MajorityClassBaseline().fit(tr["message"], ytr),
              "keyword_router_baseline": KeywordRouterBaseline(),
              "tfidf_logreg": build_tfidf_lr(training["models"]["tfidf_logreg"]["best_C"]).fit(tr["message"].tolist(), ytr),
              "tfidf_linear_svm": build_tfidf_svm(training["models"]["tfidf_linear_svm"]["best_C"]).fit(tr["message"].tolist(), ytr)}
    models[prod_name] = joblib.load(MODEL_PATH)  # the exact deployed artefact
    preds, probas = {}, {}
    for name, m in models.items():
        for sname, sdf in (("train", tr), ("val", va), ("test", te), ("unseen", un)):
            preds[(name, sname)] = list(m.predict(sdf["message"].tolist()))
            if hasattr(m, "predict_proba"):
                probas[(name, sname)] = m.predict_proba(sdf["message"].tolist())
    head_path = MODELS_DIR / "embedding_lr_head.joblib"
    if head_path.exists():
        head = joblib.load(head_path)
        for sname, sdf in (("train", tr), ("val", va), ("test", te), ("unseen", un)):
            E = load_or_compute_embeddings(sdf["id"].tolist(), sdf["message"].tolist())
            preds[("embeddings_logreg", sname)] = list(head.predict(E))
            probas[("embeddings_logreg", sname)] = head.predict_proba(E)
            # exploratory, NOT used for model selection: average of TF-IDF LR and embedding probabilities
            avg = (probas[(prod_name, sname)] + probas[("embeddings_logreg", sname)]) / 2
            preds[("tfidf_embeddings_softvote", sname)] = list(np.array(head.classes_)[avg.argmax(1)])
    names = sorted({k[0] for k in preds}, key=list(MODEL_LABELS).index)
    for name in names:
        summary["models"][name] = {s: metric_block(d["intent"], preds[(name, s)])
                                   for s, d in (("train", tr), ("val", va), ("test", te), ("unseen", un))}
    summary["models"]["tfidf_embeddings_softvote"]["note"] = (
        "Exploratory post-hoc combination; not used for model selection or deployment.")

    # ---- production model details ----
    p_test, p_un = preds[(prod_name, "test")], preds[(prod_name, "unseen")]
    summary["production"] = {
        "test": {**metric_block(te["intent"], p_test), "per_class": per_class(te["intent"], p_test),
                 "confusion_matrix": plot_confusion(te["intent"], p_test, "Confusion matrix - held-out test (n=%d)" % len(te), FIGURES_DIR / "confusion_matrix_test.png")},
        "unseen": {**metric_block(un["intent"], p_un), "per_class": per_class(un["intent"], p_un),
                   "confusion_matrix": plot_confusion(un["intent"], p_un, "Confusion matrix - unseen-template set (n=%d)" % len(un), FIGURES_DIR / "confusion_matrix_unseen.png")},
        "labels_order": INTENTS,
    }
    gap = summary["models"][prod_name]["train"]["macro_f1"] - summary["models"][prod_name]["val"]["macro_f1"]
    summary["overfitting"] = {"train_macro_f1": summary["models"][prod_name]["train"]["macro_f1"],
                              "val_macro_f1": summary["models"][prod_name]["val"]["macro_f1"],
                              "test_macro_f1": summary["models"][prod_name]["test"]["macro_f1"],
                              "unseen_macro_f1": summary["models"][prod_name]["unseen"]["macro_f1"],
                              "train_val_gap": round(gap, 4),
                              "C_grid": training["models"][prod_name]["grid"]}

    # ---- per language-style group (SOP-9.3) ----
    summary["per_language_style"] = {}
    for sname, sdf, p in (("test", te, p_test), ("unseen", un, p_un)):
        g = {}
        for style, idx in sdf.groupby("language_style").groups.items():
            idx = list(idx)
            g[style] = {"n": len(idx), **metric_block(sdf.loc[idx, "intent"], [p[i] for i in idx])}
        summary["per_language_style"][sname] = g

    # ---- human review flag ----
    conf_test = probas[(prod_name, "test")].max(1)
    conf_un = probas[(prod_name, "unseen")].max(1)
    conf_val = probas[(prod_name, "val")].max(1)
    summary["human_review"] = {"test": review_analysis(te["intent"], p_test, conf_test),
                               "unseen": review_analysis(un["intent"], p_un, conf_un)}
    sweep = []
    for th in np.round(np.arange(0.30, 0.91, 0.05), 2):
        for sname, y, p, c in (("val", va["intent"], preds[(prod_name, "val")], conf_val), ("unseen", un["intent"], p_un, conf_un)):
            r = review_analysis(y, p, c, float(th))
            sweep.append({"set": sname, "threshold": float(th), "flag_rate": r["flag_rate"],
                          "accuracy_unflagged": r["accuracy_unflagged"], "silent_misroute_pct": r["silent_misroute_pct"]})
    summary["threshold_sweep"] = sweep

    # ---- extraction ----
    ext_test, _ = extraction_scores(te)
    ext_un, ext_un_preds = extraction_scores(un)
    ext_all, ext_all_preds = extraction_scores(df)
    summary["extraction"] = {"test": ext_test, "unseen": ext_un, "full_dataset": ext_all,
                             "note": "Rules were written while inspecting the main dataset, so the unseen set is the fairest extraction measure."}

    # ---- latency ----
    t0 = time.perf_counter()
    joblib.load(MODEL_PATH)
    load_ms = (time.perf_counter() - t0) * 1000
    agent = InquiryTriageAgent()
    lat, lat_times = measure_latency(agent, te["message"].tolist() + un["message"].tolist())
    lat["model_load_ms"] = round(load_ms, 1)
    summary["latency"] = lat

    # ---- error analysis ----
    vocab = {w for t in tr["message"] for w in normalize_roman_urdu(t).split()}
    errors = []
    for sname, sdf, p, conf in (("test", te, p_test, conf_test), ("unseen", un, p_un, conf_un)):
        for i, row in sdf.iterrows():
            if row["intent"] != p[i]:
                errors.append({"set": sname, "id": row["id"], "type": "intent", "message": row["message"],
                               "true": row["intent"], "predicted": p[i], "confidence": round(float(conf[i]), 3),
                               "flagged_for_review": bool(conf[i] < CONFIDENCE_THRESHOLD),
                               "cause": categorise_error(row["message"], row["intent"], p[i], vocab)})
    for sname, sdf, eps in (("unseen", un, ext_un_preds), ("full_dataset", df, ext_all_preds)):
        for (i, row), pr in zip(sdf.iterrows(), eps):
            for f in ENTITY_FIELDS:
                g = row[f] if row[f] else None
                if g != pr[f]:
                    cause = "missed value" if pr[f] is None else ("false positive" if g is None else "wrong value")
                    errors.append({"set": sname, "id": row["id"], "type": f"extraction:{f}", "message": row["message"],
                                   "true": g, "predicted": pr[f], "confidence": None, "flagged_for_review": None,
                                   "cause": f"Extraction {cause}"})
    err_df = pd.DataFrame(errors)
    err_df.to_csv(REPORTS_DIR / "error_analysis.csv", index=False)
    summary["error_analysis"] = {"n_errors": len(errors),
                                 "by_cause": err_df["cause"].value_counts().to_dict() if len(err_df) else {},
                                 "examples": errors}

    # ---- targets ----
    summary["targets"] = {
        "test_macro_f1>=0.85": summary["production"]["test"]["macro_f1"] >= 0.85,
        "unseen_macro_f1>=0.80": summary["production"]["unseen"]["macro_f1"] >= 0.80,
        "extraction_exact_match>=0.80 (unseen, every field)": all(ext_un[f]["exact_match_all_rows"] >= 0.80 for f in ENTITY_FIELDS),
        "extraction_accuracy_when_present>=0.80 (unseen, every field)": all((ext_un[f]["accuracy_when_present"] or 0) >= 0.80 for f in ENTITY_FIELDS),
        "latency<2s": lat["meets_requirement"],
    }
    make_figures(summary, df, lat_times)
    EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"production_model": prod_name, "test": summary["production"]["test"]["macro_f1"],
                      "unseen": summary["production"]["unseen"]["macro_f1"], "targets": summary["targets"],
                      "latency": lat, "review": summary["human_review"]}, indent=2))
    return summary


def make_figures(summary: dict, df: pd.DataFrame, lat_times: list[float]) -> None:
    """Model comparison, overfitting, extraction, threshold sweep, latency, data distribution."""
    rows = []
    for name, m in summary["models"].items():
        for s in ("val", "test", "unseen"):
            rows.append({"Model": MODEL_LABELS[name], "Set": s, "Macro-F1": m[s]["macro_f1"]})
    comp = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=comp, x="Model", y="Macro-F1", hue="Set", ax=ax, palette="viridis")
    ax.axhline(0.85, ls="--", c="crimson", lw=1, label="Test target 0.85")
    ax.axhline(0.80, ls=":", c="darkorange", lw=1, label="Unseen target 0.80")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1 (0-1)")
    ax.set_xlabel("")
    ax.set_title("Intent classification: baselines vs models")
    ax.legend(loc="lower right", fontsize=8)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    grid = pd.DataFrame([{"C": g["C"], "Train": g["train"]["macro_f1"], "Validation": g["val"]["macro_f1"]}
                         for g in summary["overfitting"]["C_grid"]])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(grid["C"], grid["Train"], "o-", label="Train")
    ax.plot(grid["C"], grid["Validation"], "s-", label="Validation")
    ax.set_xscale("log")
    ax.set_xlabel("Inverse regularisation strength C (log scale)")
    ax.set_ylabel("Macro-F1 (0-1)")
    ax.set_title("Train vs validation macro-F1 (%s)" % MODEL_LABELS[summary["production_model"]])
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "overfitting_curve.png", dpi=150)
    plt.close(fig)

    ext = summary["extraction"]
    erows = [{"Field": f, "Set": s, "Exact match": ext[k][f]["exact_match_all_rows"]}
             for f in ENTITY_FIELDS for s, k in (("Test split", "test"), ("Unseen set", "unseen"))]
    erows += [{"Field": f, "Set": "Unseen (field present)", "Exact match": ext["unseen"][f]["accuracy_when_present"] or 0}
              for f in ENTITY_FIELDS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.barplot(data=pd.DataFrame(erows), x="Field", y="Exact match", hue="Set", ax=ax, palette="crest")
    ax.axhline(0.80, ls="--", c="crimson", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Field-level exact match (0-1)")
    ax.set_title("Profile extraction accuracy per field (target 0.80 dashed)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "extraction_accuracy.png", dpi=150)
    plt.close(fig)

    sw = pd.DataFrame(summary["threshold_sweep"])
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    for sname, mk in (("val", "o"), ("unseen", "s")):
        d = sw[sw["set"] == sname]
        ax1.plot(d["threshold"], d["flag_rate"], mk + "-", label=f"Flag rate ({sname})")
        ax1.plot(d["threshold"], d["accuracy_unflagged"], mk + "--", label=f"Accuracy of auto-routed ({sname})")
    ax1.axvline(CONFIDENCE_THRESHOLD, c="grey", ls=":", label="Chosen threshold 0.60")
    ax1.set_xlabel("Confidence threshold (max class probability)")
    ax1.set_ylabel("Proportion (0-1)")
    ax1.set_title("Human-review trade-off vs threshold")
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(lat_times, bins=30, color="teal")
    ax.set_xlabel("End-to-end latency per message (ms)")
    ax.set_ylabel("Number of messages")
    ax.set_title("Pipeline latency (p95 = %.1f ms, limit 2000 ms)" % summary["latency"]["p95_ms"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "latency_histogram.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=df, y="intent", order=INTENTS, ax=axes[0], color="steelblue")
    axes[0].set_xlabel("Number of messages")
    axes[0].set_ylabel("Intent")
    axes[0].set_title("Class distribution (n=%d)" % len(df))
    sns.countplot(data=df, x="language_style", ax=axes[1], color="darkseagreen",
                  order=["english", "mixed", "roman_urdu"])
    axes[1].set_xlabel("Language style")
    axes[1].set_ylabel("Number of messages")
    axes[1].set_title("Language-style distribution")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "data_distribution.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
