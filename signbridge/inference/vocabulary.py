"""Conversation vocabulary: restrict live recognition to everyday signs.

Choosing among ~100 everyday signs instead of all 2,731 glosses makes live
recognition far more reliable and gives the translation step clean input.
The benchmark numbers in the README are always reported on the full vocabulary.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Sequence, Tuple

# Base words; every class matching WORD or WORD<digits> (e.g. WANT1, WANT2) is included.
CONVERSATION_WORDS: Tuple[str, ...] = (
    # greetings and politeness
    "HELLO", "BYE", "THANKYOU", "PLEASE", "SORRY", "YES", "NO", "NICE", "MEET", "WELCOME", "EXCUSE",
    # people and pronouns
    "ME", "YOU", "MY", "YOUR", "HE", "WE", "THEY", "FRIEND", "FAMILY", "MOTHER", "FATHER",
    "BROTHER", "SISTER", "BABY", "TEACHER", "STUDENT", "DOCTOR", "DEAF", "HEARING", "PERSON",
    # questions
    "WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW", "WHICH",
    # verbs and needs
    "WANT", "NEED", "LIKE", "LOVE", "HAVE", "GO", "COME", "EAT", "DRINK", "HELP", "LEARN", "SIGN",
    "UNDERSTAND", "KNOW", "THINK", "WORK", "PLAY", "SLEEP", "BUY", "MAKE", "SEE", "LOOK", "WAIT",
    "STOP", "FINISH", "WILL", "CAN", "NOT", "MORE", "AGAIN", "NAME",
    # things and places
    "WATER", "HOME", "SCHOOL", "BATHROOM", "HOSPITAL", "BOOK", "PHONE", "CAR", "MONEY", "FOOD",
    "STORE", "CLASS", "COLLEGE",
    # time
    "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "MORNING", "NIGHT", "TIME", "DAY", "WEEK",
    # feelings and descriptions
    "GOOD", "BAD", "HAPPY", "SAD", "TIRED", "HUNGRY", "SICK", "FINE", "BEAUTIFUL", "HOT", "COLD",
)

# Renormalise over at least this much probability mass, so a sign that is not in the
# conversation list stays low-confidence (and is filtered) instead of being forced
# into a confident wrong word.
MIN_RENORM_MASS = 0.35


@lru_cache(maxsize=8)
def conversation_glosses(class_names: Tuple[str, ...]) -> FrozenSet[str]:
    allowed = set()
    patterns = [re.compile(re.escape(w) + r"\d*") for w in CONVERSATION_WORDS]
    for g in class_names:
        if any(p.fullmatch(g) for p in patterns):
            allowed.add(g)
    return frozenset(allowed)


def _pct(c: Any) -> float:
    v = float(c or 0.0)
    return v * 100.0 if v <= 1.0 else v


def restrict_prediction(result: Dict[str, Any], allowed: FrozenSet[str], top_k: int = 5) -> Dict[str, Any]:
    """Keep only allowed glosses in a prediction result and renormalise their confidences.

    Expects ``result["top_k"]`` to hold the full (or a long) ranked candidate list with
    confidences in percent. NO_SIGN decisions made by the predictor are preserved.
    """
    cands: List[Dict[str, Any]] = list(result.get("top_k") or [])
    kept = [dict(c) for c in cands if str(c.get("gloss", "")) in allowed]
    mass = sum(_pct(c.get("confidence")) for c in kept) / 100.0
    denom = max(mass, MIN_RENORM_MASS)
    for c in kept:
        c["confidence"] = round(_pct(c.get("confidence")) / denom, 2)
    kept = kept[: max(1, top_k)]

    result["top_k"] = kept
    result["vocabulary"] = "conversation"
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


def class_names_of(predictor: Any) -> Tuple[str, ...]:
    names: Sequence[str] = getattr(predictor, "class_names", None) or ()
    return tuple(names)
