"""Model builders shared by training, evaluation and the notebooks."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from .config import EMBEDDING_MODEL_NAME, EMBEDDINGS_CACHE, SEED
from .preprocess import clean_text, preprocess_series


def tfidf_features() -> FeatureUnion:
    """Word 1-2 grams + character 3-5 grams (char n-grams absorb Roman-Urdu spelling noise)."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])


def build_tfidf_lr(C: float = 10.0) -> Pipeline:
    """Model 1a: normalise -> TF-IDF union -> multinomial Logistic Regression."""
    return Pipeline([
        ("normalise", FunctionTransformer(preprocess_series)),
        ("features", tfidf_features()),
        ("clf", LogisticRegression(C=C, max_iter=5000, random_state=SEED)),
    ])


def build_tfidf_svm(C: float = 1.0) -> Pipeline:
    """Model 1b: TF-IDF union -> Linear SVM with sigmoid calibration (gives probabilities)."""
    svm = LinearSVC(C=C, random_state=SEED)
    return Pipeline([
        ("normalise", FunctionTransformer(preprocess_series)),
        ("features", tfidf_features()),
        ("clf", CalibratedClassifierCV(svm, method="sigmoid", cv=5)),
    ])


def build_embedding_head(C: float = 1.0) -> Pipeline:
    """Model 2 head: standardise sentence embeddings -> Logistic Regression."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=5000, random_state=SEED)),
    ])


def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode texts with the pretrained multilingual MiniLM (needs sentence-transformers)."""
    from sentence_transformers import SentenceTransformer  # heavy, imported lazily

    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    return model.encode([clean_text(t) for t in texts], batch_size=batch_size,
                        show_progress_bar=False, normalize_embeddings=True)


def load_or_compute_embeddings(ids: list[str], texts: list[str]) -> np.ndarray:
    """Return embeddings for ids, using models/embeddings_cache.npz when available.

    The cache only stores frozen pretrained-encoder outputs (no labels), so it
    does not leak information; it lets notebooks run without installing torch.
    """
    cache: dict[str, np.ndarray] = {}
    if EMBEDDINGS_CACHE.exists():
        z = np.load(EMBEDDINGS_CACHE, allow_pickle=False)
        cache = dict(zip(z["ids"].tolist(), z["vectors"]))
    missing = [(i, t) for i, t in zip(ids, texts) if i not in cache]
    if missing:
        vecs = encode_texts([t for _, t in missing])
        for (i, _), v in zip(missing, vecs):
            cache[i] = v
        all_ids = sorted(cache)
        np.savez_compressed(EMBEDDINGS_CACHE, ids=np.array(all_ids),
                            vectors=np.stack([cache[i] for i in all_ids]).astype(np.float16))
    return np.stack([cache[i] for i in ids]).astype(np.float32)
