"""Prediction, personalization and translation helpers shared by the API routes."""

import logging
import re
from datetime import UTC, datetime
from typing import Any

import numpy as np
from fastapi import HTTPException

from signbridge.inference.vocabulary import class_names_of, conversation_glosses, demo_glosses, restrict_prediction
from signbridge.language.asl_grammar import asl_rules_to_english
from signbridge.web import runtime

logger = logging.getLogger(__name__)


def internal_error(context: str, exc: Exception) -> HTTPException:
    """Log the full error server-side and return a generic message that leaks no internals."""
    logger.exception("%s failed: %s", context, exc)
    return HTTPException(status_code=500, detail=f"{context} failed. Please try again.")


def safe_user_id(user_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user_id):
        raise HTTPException(status_code=400, detail="user_id may contain only letters, numbers, '_' and '-'.")
    return user_id


def personalized_result(
    result: dict[str, Any],
    user_id: str,
    enabled: bool,
    sequence_np: Any | None = None,
) -> dict[str, Any]:
    uid = safe_user_id(user_id)
    if not enabled:
        return runtime.personalization_router._no_personalization(result.get("top_k", []))
    prototypes = runtime.personalization_manager.get_all_prototypes(uid)
    if not prototypes:
        return runtime.personalization_router._no_personalization(result.get("top_k", []))

    raw_emb = result.get("embedding")
    if (not raw_emb or len(raw_emb) == 0) and sequence_np is not None:
        # Ensure consistent 512-d Conformer embedding even when running Demo 50 fast variant
        try:
            pro_pred = runtime.get_predictor("production_exp13")
            emb_vec = pro_pred.extract_embedding(sequence_np, is_normalized=False)
            raw_emb = emb_vec.astype(np.float32)
        except Exception:
            raw_emb = None

    sample_banks = runtime.personalization_manager.get_all_sample_banks(uid)
    return runtime.personalization_router.route_prediction(
        result.get("top_k", []),
        np.asarray(raw_emb, dtype=np.float32) if raw_emb is not None and len(raw_emb) > 0 else None,
        prototypes,
        user_id=uid,
        sample_banks=sample_banks,
    )


def apply_personalization_override(
    result: dict[str, Any],
    sequence_np: Any,
    user_id: str,
    enabled: bool,
) -> dict[str, Any]:
    pers = personalized_result(result, user_id, enabled, sequence_np=sequence_np)
    result["personalization"] = pers
    result["is_custom_sign"] = False
    has_motion = int(result.get("active_frames", 0)) >= 6 and float(result.get("motion_score", 0.0)) >= 0.008
    can_override = (
        bool(pers.get("matched"))
        and bool(pers.get("override_gloss"))
        and (not result.get("is_no_sign", False) or (pers.get("mode") == "override" and has_motion))
    )
    if can_override:
        ov_g = str(pers["override_gloss"])
        ov_c = float(pers.get("confidence", result.get("confidence", 0.0)))
        merged_conf = round(
            max(float(result.get("confidence", 0.0)) if not result.get("is_no_sign", False) else 0.0, ov_c), 2
        )
        result["predicted_gloss"] = ov_g
        result["gloss"] = ov_g
        result["confidence"] = merged_conf
        result["is_no_sign"] = False
        result["is_custom_sign"] = True
        result["top_k"] = [{"gloss": ov_g, "confidence": merged_conf, "custom": True}] + [
            c for c in result.get("top_k", []) if str(c.get("gloss", "")).upper() != ov_g.upper()
        ][:4]
    return result


def translate_gloss_sequence(
    glosses: list[str],
    hypotheses: list[list[dict[str, Any]]] | None = None,
    non_manual: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cleaned = [g.strip().upper().rstrip("0123456789").removesuffix("/IT") for g in glosses if g.strip()]
    if not cleaned:
        return {"english": "", "glosses": [], "latency_ms": 0.0, "engine": "None", "status": "empty"}

    res = runtime.groq_service.translate_glosses(cleaned, hypotheses=hypotheses, non_manual=non_manual)
    if not res.get("english"):
        res = runtime.qwen_service.translate_glosses(cleaned, hypotheses=hypotheses, non_manual=non_manual)
    if res.get("status") == "success" and res.get("english"):
        return {
            "english": res["english"],
            "glosses": cleaned,
            "latency_ms": res["latency_ms"],
            "engine": res.get("engine", "Groq AI"),
            "llm_available": runtime.groq_service.is_available() or runtime.qwen_service.is_available(),
            "status": "success",
            "error": None,
        }
    english = asl_rules_to_english(cleaned, non_manual=non_manual)
    return {
        "english": english,
        "glosses": cleaned,
        "latency_ms": res.get("latency_ms", 0.0),
        "engine": "Fast Local ASL-Grammar NLP",
        "llm_available": False,
        "status": "fallback",
        "error": res.get("error"),
    }


def predict_with_vocabulary(
    predictor: Any, sequence: np.ndarray, top_k: int, vocabulary: str = "full"
) -> dict[str, Any]:
    """Run the predictor; in conversation/demo mode, rank only that restricted vocabulary."""
    names = class_names_of(predictor)
    if vocabulary not in ("conversation", "demo") or not names:
        return predictor.predict_sequence(sequence, is_normalized=False, top_k=top_k)
    res = predictor.predict_sequence(sequence, is_normalized=False, top_k=len(names))
    allowed = demo_glosses(names) if vocabulary == "demo" else conversation_glosses(names)
    return restrict_prediction(res, allowed, top_k=top_k, label=vocabulary)


def make_continuous_predict_fn(predictor: Any, user_id: str, personalization_enabled: bool, vocabulary: str = "full"):
    def _predict_fn(seq32: np.ndarray, k: int) -> dict[str, Any]:
        res = predict_with_vocabulary(predictor, seq32, k, vocabulary)
        return apply_personalization_override(res, seq32, user_id, personalization_enabled)

    return _predict_fn


def build_prediction_diagnostics(
    seq_np: np.ndarray,
    result: dict[str, Any],
    mode: str | None = None,
    window_number: int | None = None,
    hand_stats: dict[str, Any] | None = None,
    model_variant: str = "production_exp7",
) -> dict[str, Any]:
    """Build raw model telemetry without applying frontend temporal filtering."""

    T = int(seq_np.shape[0])
    hand0_active = ~np.all(seq_np[:, :21, :] == 0, axis=(1, 2))
    hand1_active = ~np.all(seq_np[:, 21:, :] == 0, axis=(1, 2))
    active = hand0_active | hand1_active
    predictions = result.get("top_k", [])
    top1 = predictions[0] if predictions else {}
    top2 = predictions[1] if len(predictions) > 1 else {}
    top1_confidence = float(top1.get("confidence", 0.0))
    top2_confidence = float(top2.get("confidence", 0.0))
    margin = top1_confidence - top2_confidence
    confidence_threshold = 45.0
    margin_threshold = 4.0
    passes_confidence = top1_confidence >= confidence_threshold
    passes_margin = margin >= margin_threshold

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "window_number": window_number,
        "mode": mode,
        "model_variant": model_variant,
        "frame_stats": {
            "total_frames": T,
            "active_frames": int(np.sum(active)),
            "active_frame_percentage": round(float(np.mean(active) * 100) if T else 0.0, 1),
            "zero_frame_percentage": round(float(np.mean(~active) * 100) if T else 0.0, 1),
            "hand0_active_frames": int(np.sum(hand0_active)),
            "hand1_active_frames": int(np.sum(hand1_active)),
            "hand_stats": hand_stats or {},
        },
        "raw_predictions": {
            "top1": {
                "class": top1.get("gloss"),
                "confidence": round(top1_confidence, 4),
            },
            "top2": {
                "class": top2.get("gloss"),
                "confidence": round(top2_confidence, 4),
            },
            "margin": round(margin, 4),
            "all_predictions": predictions,
        },
        "filter_analysis": {
            "current_thresholds": {
                "confidence": confidence_threshold,
                "margin": margin_threshold,
            },
            "passes_confidence": passes_confidence,
            "passes_margin": passes_margin,
            "would_pass_filter": passes_confidence and passes_margin,
            "reason": (
                "both thresholds met"
                if passes_confidence and passes_margin
                else "confidence below threshold"
                if not passes_confidence
                else "margin below threshold"
            ),
        },
        "hand_stability": analyze_hand_stability(seq_np),
    }


def analyze_hand_stability(seq_np: np.ndarray) -> dict[str, Any]:
    """Analyze hand ordering stability across frames."""
    T = seq_np.shape[0]
    hand_swaps = 0

    for t in range(T):
        # Check if both hands are present in this frame
        h0_present = not np.allclose(seq_np[t, :21], 0)
        h1_present = not np.allclose(seq_np[t, 21:], 0)

        if h0_present and h1_present:
            # Get wrist X coordinates
            h0_wrist_x = seq_np[t, 0, 0]
            h1_wrist_x = seq_np[t, 21, 0]

            # Check if ordering is consistent (left hand should have smaller X)
            if t > 0:
                # Compare with previous frame if both were present
                prev_h0_present = not np.allclose(seq_np[t - 1, :21], 0)
                prev_h1_present = not np.allclose(seq_np[t - 1, 21:], 0)

                if prev_h0_present and prev_h1_present:
                    prev_h0_wrist_x = seq_np[t - 1, 0, 0]
                    prev_h1_wrist_x = seq_np[t - 1, 21, 0]

                    # Check if hand identities swapped
                    h0_was_left = prev_h0_wrist_x < prev_h1_wrist_x
                    h0_is_left = h0_wrist_x < h1_wrist_x

                    if h0_was_left != h0_is_left:
                        hand_swaps += 1

    stability_score = 100 * (1 - hand_swaps / max(1, T))

    return {
        "total_frames_analyzed": T,
        "hand_swaps_detected": hand_swaps,
        "swap_percentage": round(100 * hand_swaps / max(1, T), 1),
        "stability_score": round(stability_score, 1),
        "interpretation": "excellent"
        if stability_score > 95
        else "good"
        if stability_score > 85
        else "poor"
        if stability_score > 70
        else "unstable",
    }
