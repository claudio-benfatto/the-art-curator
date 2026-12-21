"""Comparing text: how two names or titles are judged the same, and whether a claim is a passage
of a text. Pure functions, no I/O.

The core and the pipelines share these, so a title compares one way everywhere: the curation eval
finding a recommended title in a reply, the retrieval eval keying its labels, and the GRAF pipeline
joining venues and merging extracted shows. `queries/events.py` follows `normalize_name` in SQL
(`_match_key`).
"""

import html
import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WORD = re.compile(r"\w+")


def normalize_name(name: str) -> str:
    """A comparable form of a display name.

    NFKD then drop combining marks, so `àngels barcelona` and `angels barcelona` agree; `&` becomes
    ` and ` rather than vanishing, so `L&B Gallery` does not collapse to `lb gallery` and collide
    with something else; everything else non-alphanumeric becomes a single space.

    HTML entities are unescaped first: GRAF serves `L&amp;B Gallery` as both a term name and a
    profile name, and comparing one escaped form against another is how a join silently misses.
    """
    text = html.unescape(name).strip() if isinstance(name, str) else ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("&", " and ")
    return _NON_ALNUM.sub(" ", text).strip()


def title_key(title: str) -> str:
    """What makes two titles one show: `Prova U`, `PROVA U` and `Prova U.` agree."""
    return normalize_name(title) or title.casefold().strip()


def _words(text: str) -> str:
    return " ".join(_WORD.findall(text.casefold()))


def is_passage(claim: str, text: str) -> bool:
    """`claim` is a run of whole words of `text`."""
    words = _words(claim)
    return bool(words) and f" {words} " in f" {_words(text)} "
