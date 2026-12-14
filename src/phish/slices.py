"""Shared loading of the processed splits / shift slices and score bookkeeping."""
from __future__ import annotations

import pickle

import joblib
import numpy as np
import pandas as pd

from .data import MODELS, PROCESSED, RESULTS

SLICE_FILES = {"S1": "shift_S1_platforms.pkl", "S2a": "shift_S2a_neutral_subdomains.pkl",
               "S2b": "shift_S2b_auth_subdomains.pkl"}
SCORES = RESULTS / "scores"


def load_all():
    """-> (frames, X, y, bundle) for train / val / test / S1 / S2a / S2b."""
    bundle = joblib.load(MODELS / "preprocessor.joblib")
    pre, feats = bundle["pre"], bundle["features"]
    main = pd.read_pickle(PROCESSED / "main.pkl")
    frames = {s: main[main.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    frames.update({k: pd.read_pickle(PROCESSED / f).reset_index(drop=True) for k, f in SLICE_FILES.items()})
    X = {k: pre.transform(v[feats + ["suffix"]]).astype(np.float32) for k, v in frames.items()}
    y = {k: v["y"].to_numpy().astype(int) for k, v in frames.items()}
    return frames, X, y, bundle


def save_scores(model: str, seed: int, scores: dict, threshold: float, info: dict) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    with open(SCORES / f"{model}_seed{seed}.pkl", "wb") as f:
        pickle.dump({"model": model, "seed": seed, "scores": scores, "threshold": threshold, "info": info}, f)


def load_scores(model: str, seed: int) -> dict:
    with open(SCORES / f"{model}_seed{seed}.pkl", "rb") as f:
        return pickle.load(f)
