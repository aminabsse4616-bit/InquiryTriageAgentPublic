"""Data loading and the leak-free stratified 70/15/15 split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATASET_PATH, ENTITY_FIELDS, SEED, SPLITS_PATH, UNSEEN_PATH


def load_dataset(path=DATASET_PATH) -> pd.DataFrame:
    """Read a labelled CSV; absent entity values are empty strings ("")."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ENTITY_FIELDS:
        df[col] = df[col].fillna("").astype(str)
    return df


def load_unseen() -> pd.DataFrame:
    """Read the independently written unseen-template test set."""
    return load_dataset(UNSEEN_PATH)


def make_splits(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Stratified 70/15/15 split on the intent label, done before any fitting."""
    ids = df["id"].to_numpy(dtype=object)
    y = df["intent"].to_numpy(dtype=object)
    train_ids, rest_ids, _, y_rest = train_test_split(ids, y, test_size=0.30, stratify=y, random_state=seed)
    val_ids, test_ids = train_test_split(rest_ids, test_size=0.50, stratify=y_rest, random_state=seed)
    split = {i: "train" for i in train_ids}
    split.update({i: "val" for i in val_ids})
    split.update({i: "test" for i in test_ids})
    return pd.Series([split[i] for i in ids], index=list(ids), name="split")


def get_splits(df: pd.DataFrame | None = None, save: bool = False) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test"} DataFrames (re-creates the same split from SEED)."""
    df = load_dataset() if df is None else df
    split = make_splits(df)
    if save:
        split.reset_index().rename(columns={"index": "id"}).to_csv(SPLITS_PATH, index=False)
    df = df.assign(split=df["id"].map(split))
    return {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
