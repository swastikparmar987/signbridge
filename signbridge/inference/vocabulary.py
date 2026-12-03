"""Conversation vocabulary: restrict live recognition to everyday signs.

Choosing among ~100 everyday signs instead of all 2,731 glosses makes live
recognition far more reliable and gives the translation step clean input.
The benchmark numbers in the README are always reported on the full vocabulary.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

# Base words; every class matching WORD or WORD<digits> (e.g. WANT1, WANT2) is included.
CONVERSATION_WORDS: tuple[str, ...] = (
    # greetings and politeness
    "HELLO",
    "BYE",
    "THANKYOU",
    "PLEASE",
    "SORRY",
    "YES",
    "NO",
    "NICE",
    "MEET",
    "WELCOME",
    "EXCUSE",
    # people and pronouns
    "ME",
    "YOU",
    "MY",
    "YOUR",
    "HE",
    "WE",
    "THEY",
    "FRIEND",
    "FAMILY",
    "MOTHER",
    "FATHER",
    "BROTHER",
    "SISTER",
    "BABY",
    "TEACHER",
    "STUDENT",
    "DOCTOR",
    "DEAF",
    "HEARING",
    "PERSON",
    # questions
    "WHAT",
    "WHERE",
    "WHEN",
    "WHO",
    "WHY",
    "HOW",
    "WHICH",
    # verbs and needs
    "WANT",
    "NEED",
    "LIKE",
    "LOVE",
    "HAVE",
    "GO",
    "COME",
    "EAT",
    "DRINK",
    "HELP",
    "LEARN",
    "SIGN",
    "UNDERSTAND",
    "KNOW",
    "THINK",
    "WORK",
    "PLAY",
    "SLEEP",
    "BUY",
    "MAKE",
    "SEE",
    "LOOK",
    "WAIT",
    "STOP",
    "FINISH",
    "WILL",
    "CAN",
    "NOT",
    "MORE",
    "AGAIN",
    "NAME",
    # things and places
    "WATER",
    "HOME",
    "SCHOOL",
    "BATHROOM",
    "HOSPITAL",
    "BOOK",
    "PHONE",
    "CAR",
    "MONEY",
    "FOOD",
    "STORE",
    "CLASS",
    "COLLEGE",
    # time
    "TODAY",
    "TOMORROW",
    "YESTERDAY",
    "NOW",
    "LATER",
    "MORNING",
    "NIGHT",
    "TIME",
    "DAY",
    "WEEK",
    # feelings and descriptions
    "GOOD",
    "BAD",
    "HAPPY",
    "SAD",
    "TIRED",
    "HUNGRY",
    "SICK",
    "FINE",
    "BEAUTIFUL",
    "HOT",
    "COLD",
)

# Demo vocabulary: everyday signs that scored >=91% top-1 (most 100%) on the ASL Citizen
# test set in conversation mode. Fewer, highly separable choices make live demos reliable.
DEMO_WORDS: tuple[str, ...] = (
    "HELLO",
    "BYE",
    "YES",
    "NO",
    "SORRY",
    "NAME",
    "ME",
    "MY",
    "YOU",
    "YOUR",
    "WE",
    "FAMILY",
    "FRIEND",
    "TEACHER",
    "STUDENT",
    "WHERE",
    "WHY",
    "WHICH",
    "HAVE",
    "LEARN",
    "SIGN",
    "SEE",
    "UNDERSTAND",
    "THINK",
    "NEED",
    "LIKE",
    "LOVE",
    "WORK",
    "EAT",
    "DRINK",
    "SLEEP",
    "FINISH",
    "MORE",
    "WATER",
    "HOME",
    "PHONE",
    "BOOK",
    "CAR",
    "CLASS",
    "NOW",
    "LATER",
    "YESTERDAY",
    "MORNING",
    "HAPPY",
    "SAD",
    "TIRED",
    "SICK",
    "COLD",
    "HEARING",
)

# Renormalise over at least this much probability mass, so a sign that is not in the
# conversation list stays low-confidence (and is filtered) instead of being forced
# into a confident wrong word.
MIN_RENORM_MASS = 0.35


def _expand_words(words: tuple[str, ...], class_names: tuple[str, ...]) -> frozenset[str]:
    patterns = [re.compile(re.escape(w) + r"\d*") for w in words]
    return frozenset(g for g in class_names if any(p.fullmatch(g) for p in patterns))


@lru_cache(maxsize=8)
def conversation_glosses(class_names: tuple[str, ...]) -> frozenset[str]:
    return _expand_words(CONVERSATION_WORDS, class_names)


@lru_cache(maxsize=8)
def demo_glosses(class_names: tuple[str, ...]) -> frozenset[str]:
    return _expand_words(DEMO_WORDS, class_names)


def base_word(gloss: str) -> str:
    """WANT1 / WANT2 -> WANT. Numbered variants are the same English word."""
    return re.sub(r"\d+$", "", gloss) or gloss


def restrict_prediction(
    result: dict[str, Any],
    allowed: frozenset[str],
    top_k: int = 5,
    label: str = "conversation",
) -> dict[str, Any]:
    """Keep only allowed glosses in a prediction result and renormalise their confidences.

    Numbered variants of one word (WANT1, WANT2) are merged: their probabilities are
    summed under the highest-ranked variant, so they stop splitting each other's vote.

    Expects ``result["top_k"]`` to hold the full (or a long) ranked candidate list with
    confidences in percent. NO_SIGN decisions made by the predictor are preserved.
    """
    cands: list[dict[str, Any]] = list(result.get("top_k") or [])
    # Decide fraction-vs-percent once for the whole list, not per value (a 1.0% candidate
    # must not be mistaken for a 1.0 = 100% fraction).
    scale = 100.0 if cands and max(float(c.get("confidence") or 0.0) for c in cands) <= 1.0 else 1.0
    merged: dict[str, dict[str, Any]] = {}
    for c in cands:
        gloss = str(c.get("gloss", ""))
        if gloss not in allowed:
            continue
        key = base_word(gloss)
        if key in merged:
            merged[key]["confidence"] += float(c.get("confidence") or 0.0) * scale
        else:
            entry = dict(c)
            entry["confidence"] = float(c.get("confidence") or 0.0) * scale
            merged[key] = entry
    kept = sorted(merged.values(), key=lambda c: -float(c["confidence"]))
    mass = sum(float(c["confidence"]) for c in kept) / 100.0
    denom = max(mass, MIN_RENORM_MASS)
    for c in kept:
        c["confidence"] = round(float(c["confidence"]) / denom, 2)
    kept = kept[: max(1, top_k)]

    result["top_k"] = kept
    result["vocabulary"] = label
    result["vocabulary_mass"] = round(mass, 4)
    if not kept:
        return result
    top = kept[0]
    result["raw_predicted_gloss"] = top["gloss"]
    result["raw_confidence"] = top["confidence"]
    if not result.get("is_no_sign", False):
        result["predicted_gloss"] = top["gloss"]
        if "gloss" in result:
            result["gloss"] = top["gloss"]
        result["confidence"] = top["confidence"]
    return result


def class_names_of(predictor: Any) -> tuple[str, ...]:
    names: Sequence[str] = getattr(predictor, "class_names", None) or ()
    return tuple(names)
