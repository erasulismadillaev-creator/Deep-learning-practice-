"""Loading, group-aware (registered-domain) splitting and train-only preprocessing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
SEEDS = (42, 1024, 2026)

# Held-out regime-shift scenario S1: phishing served from free hosting / site-builder /
# serverless / IPFS-gateway / dynamic-DNS infrastructure.  The list is defined by the
# *type of infrastructure* (a-priori knowledge), not by labels.  Every host whose
# registered domain is in this list is removed from train/val/test and only used for
# the shift stress test in notebook 04.
HOSTING_PLATFORMS = {
    "serverless / PaaS": ["web.app", "firebaseapp.com", "repl.co", "workers.dev", "pages.dev",
                          "glitch.me", "herokuapp.com", "vercel.app", "netlify.app", "surge.sh",
                          "pantheonsite.io", "github.io", "gitbook.io", "onrender.com",
                          "fly.dev", "ngrok.io", "ngrok-free.app", "trycloudflare.com"],
    "site builders": ["weeblysite.com", "weebly.com", "square.site", "godaddysites.com",
                      "webwave.dev", "wixsite.com", "webflow.io", "blogspot.com",
                      "000webhostapp.com", "wordpress.com", "jimdosite.com", "mystrikingly.com",
                      "yolasite.com", "site123.me", "notion.site"],
    "IPFS gateways": ["ipfs.io", "dweb.link", "cf-ipfs.com", "cloudflare-ipfs.com", "fleek.co",
                      "infura-ipfs.io", "w3s.link", "nftstorage.link", "pinata.cloud"],
    "cloud storage": ["windows.net", "amazonaws.com", "googleapis.com", "appspot.com",
                      "azurewebsites.net", "digitaloceanspaces.com", "r2.dev"],
    "dynamic DNS": ["duckdns.org", "no-ip.org", "ddns.net", "hopto.org", "zapto.org"],
}
PLATFORM_DOMAINS = frozenset(d for v in HOSTING_PLATFORMS.values() for d in v)


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Raw PhiUSIIL table. NOTE: in the original file label 1 = legitimate, 0 = phishing.
    We define the positive class as PHISHING: y = 1 - label."""
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df["y"] = (1 - df["label"]).astype("int8")
    return df


def group_split(groups: pd.Series, y: pd.Series, seed: int = 42, n_folds: int = 20,
                train_folds: int = 14, val_folds: int = 3) -> pd.Series:
    """70/15/15 split in which every registered domain (group) lives in exactly one split.

    StratifiedGroupKFold builds `n_folds` folds of whole groups with similar class balance;
    folds [0, 14) -> train, [14, 17) -> val, [17, 20) -> test (14/20 = 70 %, 3/20 = 15 %).
    Rows are never shuffled individually: whole domains move together.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(y), dtype=np.int16)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y.values, groups.values)):
        fold[idx] = k
    split = np.where(fold < train_folds, "train",
                     np.where(fold < train_folds + val_folds, "val", "test"))
    return pd.Series(split, index=y.index, name="split")


def _inf_to_nan(X):
    X = np.asarray(X, dtype=np.float64).copy()
    X[~np.isfinite(X)] = np.nan
    return X


def _signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_preprocessor(numeric_cols, cat_col: str = "suffix", max_tlds: int = 30) -> ColumnTransformer:
    """Numeric: ±Inf -> NaN -> median imputation -> signed log1p -> standardisation.
    Categorical public suffix: one-hot of the `max_tlds - 1` most frequent TRAIN suffixes
    + an 'infrequent' bucket (unseen suffixes at test time fall into it).
    Fitted on TRAIN ONLY; validation / test / shift slices are only transformed."""
    num = Pipeline([
        ("inf_to_nan", FunctionTransformer(_inf_to_nan, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    cat = OneHotEncoder(max_categories=max_tlds, handle_unknown="infrequent_if_exist",
                        sparse_output=False, dtype=np.float32)
    return ColumnTransformer([("num", num, list(numeric_cols)), ("tld", cat, [cat_col])],
                             verbose_feature_names_out=True)


def defang(url: str) -> str:
    """Make a (possibly malicious) URL non-clickable for the report."""
    return url.replace("http", "hxxp", 1).replace(".", "[.]")
