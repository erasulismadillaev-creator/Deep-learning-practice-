"""URL canonicalisation and stateless lexical features of the canonical HOST.

Why the host and not the full URL?  The leakage audit (notebook 01) shows that in
PhiUSIIL every legitimate sample was stored as ``https://www.<domain>`` with no path,
while phishing samples keep their real scheme / path / query.  Scheme, ``www.`` and
path therefore encode *how the dataset was built*, not whether a URL is malicious.
We canonicalise every URL to its lower-cased hostname without ``www.`` and describe
only that string.

Every feature below is a pure function of ONE host string: nothing is fitted on the
data (no vocabularies, corpus statistics or labels), so the extractor can be applied
to train / validation / test / shifted slices without leakage.  The only external
knowledge is static and hand-written (keyword, brand and URL-shortener lists) plus
the Public Suffix List snapshot bundled with ``tldextract`` (offline:
``suffix_list_urls=()``; ICANN section only, so ``x.web.app`` -> ``web.app``).
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd
import tldextract

_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)

SUSPICIOUS_WORDS = (
    "login", "logon", "signin", "verify", "verification", "account", "update", "secure",
    "security", "banking", "confirm", "password", "wallet", "webscr", "billing", "unlock",
    "recover", "suspend", "authenticate", "validation", "invoice", "payment", "support",
    "alert", "auth", "service", "helpdesk", "claim", "reward", "bonus", "free",
)
BRANDS = (
    "paypal", "apple", "icloud", "microsoft", "office365", "outlook", "onedrive", "netflix",
    "amazon", "facebook", "instagram", "whatsapp", "google", "gmail", "chase", "wellsfargo",
    "bankofamerica", "citibank", "hsbc", "dhl", "fedex", "usps", "docusign", "adobe",
    "dropbox", "metamask", "coinbase", "binance", "linkedin", "yahoo", "ebay", "steam",
    "roblox", "telegram", "sharepoint", "wetransfer", "trustwallet", "opensea",
)
SHORTENERS = frozenset((
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly",
    "rebrand.ly", "shorturl.at", "rb.gy", "tiny.cc", "s.id", "t.ly", "bitly.com", "v.gd",
    "qrco.de", "lnkd.in", "shorte.st", "adf.ly",
))

_CONSONANT_RUN = re.compile(r"[bcdfghjklmnpqrstvwxz]+")


def _regdom(ext) -> str:
    """eTLD+1 from a tldextract result (attribute name differs across versions)."""
    v = getattr(ext, "top_domain_under_public_suffix", None)
    if v is None:
        v = getattr(ext, "registered_domain", "")
    return v or ""


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def is_ip(host: str) -> bool:
    h = host.strip("[]")
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return bool(re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){1,3}", h))


def _max_run(s: str, pred) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if pred(ch) else 0
        best = max(best, cur)
    return best


def raw_host(url: str) -> str:
    u = str(url).strip()
    parts = urlsplit(u if "://" in u[:12] else "http://" + u)
    try:
        return (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def canonical_host(url: str) -> str:
    """'https://www.Login.Example.co.uk/path?q' -> 'login.example.co.uk'."""
    h = raw_host(url)
    return h[4:] if h.startswith("www.") else h


def split_host(host: str):
    """-> (subdomain, sld, public_suffix, registered_domain)."""
    if not host or is_ip(host):
        return "", host, "", host
    e = _TLD(host)
    reg = _regdom(e) or host
    return e.subdomain, e.domain, e.suffix, reg


def host_features(host: str) -> dict:
    sub, sld, suffix, reg = split_host(host)
    labels = [l for l in host.split(".") if l]
    sub_labels = [l for l in sub.split(".") if l]
    alpha = re.sub(r"[^a-z]", "", host)
    n = max(len(host), 1)
    switches = sum(1 for a, b in zip(host, host[1:]) if a.isdigit() != b.isdigit() and a.isalnum() and b.isalnum())
    brand_in_sub = any(b in sub for b in BRANDS)
    brand_in_sld = any(b in sld for b in BRANDS)
    brand_exact = sld in BRANDS
    return {
        # --- size / structure ---------------------------------------------------
        "host_len": len(host),
        "n_labels": len(labels),
        "n_subdomain_labels": len(sub_labels),
        "subdomain_len": len(sub),
        "sld_len": len(sld),
        "suffix_len": len(suffix),
        "suffix_n_labels": len([l for l in suffix.split(".") if l]),
        "suffix_is_cc": int(bool(suffix) and len(suffix.split(".")[-1]) == 2),
        "longest_label_len": max((len(l) for l in labels), default=0),
        "avg_label_len": sum(len(l) for l in labels) / max(len(labels), 1),
        # --- character composition ----------------------------------------------
        "n_hyphens": host.count("-"),
        "sld_n_hyphens": sld.count("-"),
        "n_digits": sum(ch.isdigit() for ch in host),
        "digit_ratio": sum(ch.isdigit() for ch in host) / n,
        "sld_digit_ratio": sum(ch.isdigit() for ch in sld) / max(len(sld), 1),
        "max_digit_run": _max_run(host, str.isdigit),
        "alpha_digit_switches": switches,
        "vowel_ratio": sum(ch in "aeiou" for ch in alpha) / max(len(alpha), 1),
        "max_consonant_run": max((len(m) for m in _CONSONANT_RUN.findall(alpha)), default=0),
        "host_entropy": _entropy(host),
        "sld_entropy": _entropy(sld),
        "subdomain_entropy": _entropy(sub),
        "n_non_ascii": sum(ord(ch) > 127 for ch in host),
        "is_punycode": int("xn--" in host),
        "host_is_ip": int(is_ip(host)),
        # --- static-knowledge flags (hand-written lists, nothing learned) -------
        "n_suspicious_words": sum(w in host for w in SUSPICIOUS_WORDS),
        "brand_in_subdomain": int(brand_in_sub),
        "brand_compound_sld": int(brand_in_sld and not brand_exact),
        "is_shortener": int(reg in SHORTENERS),
    }


FEATURE_NAMES = list(host_features("login.example.co.uk").keys())


def extract_features(hosts) -> pd.DataFrame:
    """Vectorised wrapper -> float32 DataFrame with FEATURE_NAMES columns."""
    return pd.DataFrame([host_features(h) for h in hosts], columns=FEATURE_NAMES).astype("float32")


def public_suffix(host: str) -> str:
    return split_host(host)[2] or ("<ip>" if is_ip(host) else "<none>")


def registered_domain(host: str) -> str:
    return split_host(host)[3]
