"""Small text utilities shared by the classifier, retriever and drift monitor."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an the and or of to in on at for from by with is are was were be been it this that these those "
    "i we you he she they my our your do does did done can could should would will what when where "
    "who why how which there here as if not no so than then too very just into over under about up out "
    "s t am pm".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
ABBREVIATIONS = {"lvl": "level", "approx": "approximately", "contr": "contractor", "pls": "please",
                 "rptd": "reported", "alrdy": "already", "w/o": "without", "w/": "with", "b/w": "between"}


# Irregular verb forms the suffix stemmer cannot reach (found via retrieval error analysis:
# "someone fell off a ladder" failed to match the "After a fall" section).
IRREGULAR = {"fell": "fall", "fallen": "fall", "broke": "break", "broken": "break", "froze": "freeze",
             "frozen": "freeze", "caught": "catch", "struck": "strike", "torn": "tear", "tore": "tear",
             "bent": "bend", "blew": "blow", "blown": "blow", "ran": "run", "left": "leave"}


def normalise(text: str) -> str:
    """Lowercase + expand the site shorthand we see in real reports."""
    text = text.lower()
    for short, full in ABBREVIATIONS.items():
        text = re.sub(rf"(?<![a-z]){re.escape(short)}(?![a-z])", full, text)
    return text


def stem(token: str) -> str:
    """Very light suffix stripping (good enough for BM25 on a small domain corpus)."""
    for suffix in ("ings", "ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(normalise(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(IRREGULAR.get(t, t)) for t in toks]
