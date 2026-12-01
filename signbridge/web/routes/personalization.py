"""Custom Sign Learner endpoints: per-user signs, samples and calibration."""

import json
import logging
import re
from datetime import UTC, datetime

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from signbridge.web import runtime
from signbridge.web.inference import safe_user_id
from signbridge.web.schemas import (
    PersonalizationSampleRequest,
    PersonalizationUserRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/api/personalization/profile")
async def personalization_profile(user_id: str = Query("default")):
    uid = safe_user_id(user_id)
    return {
        "profile": runtime.personalization_manager.get_profile(uid),
        "signs": runtime.personalization_manager.list_personalized_signs(uid),
        "enabled": runtime.personalization_manager.get_model_state(uid).get("enabled", False),
    }


@router.post("/api/personalization/enable")
async def personalization_enable(request: PersonalizationUserRequest):
    uid = safe_user_id(request.user_id)
    state = runtime.personalization_manager.get_model_state(uid)
    state["enabled"] = True
    state["last_updated"] = datetime.now(UTC).isoformat()
    user_dir = runtime.personalization_manager._user_dir(uid)
    user_dir.mkdir(parents=True, exist_ok=True)
    with open(runtime.personalization_manager._model_state_path(uid), "w") as f:
        json.dump(state, f, indent=2)
    return {"user_id": uid, "enabled": True}


@router.post("/api/personalization/disable")
async def personalization_disable(request: PersonalizationUserRequest):
    uid = safe_user_id(request.user_id)
    state = runtime.personalization_manager.get_model_state(uid)
    state["enabled"] = False
    state["last_updated"] = datetime.now(UTC).isoformat()
    user_dir = runtime.personalization_manager._user_dir(uid)
    user_dir.mkdir(parents=True, exist_ok=True)
    with open(runtime.personalization_manager._model_state_path(uid), "w") as f:
        json.dump(state, f, indent=2)
    return {"user_id": uid, "enabled": False}


@router.post("/api/personalization/train")
async def personalization_train(request: PersonalizationUserRequest):
    uid = safe_user_id(request.user_id)
    return runtime.personalization_manager.train_custom_model(uid)


@router.post("/api/personalization/sample")
async def personalization_sample(request: PersonalizationSampleRequest):
    uid = safe_user_id(request.user_id)
    raw_gloss = re.sub(r"[\s-]+", "_", request.gloss.strip().upper())
    if not raw_gloss or not re.fullmatch(r"[A-Z0-9_]{1,40}", raw_gloss):
        raise HTTPException(
            status_code=400,
            detail="Custom sign name must be 1-40 letters, numbers, spaces, hyphens, or underscores.",
        )
    gloss = raw_gloss
    predictor = runtime.get_predictor("production_exp13")
    sequence_np = np.asarray(request.sequence, dtype=np.float32)
    if sequence_np.shape != (32, 42, 3):
        raise HTTPException(status_code=400, detail=f"Expected sequence shape (32, 42, 3), got {sequence_np.shape}.")
    quality = runtime.personalization_manager.check_sample_quality(sequence_np)
    if not quality["valid"]:
        return JSONResponse(status_code=422, content={"accepted": False, "quality": quality})
    result = predictor.predict_sequence(sequence_np, is_normalized=False, top_k=5)
    emb = np.asarray(result.get("embedding"), dtype=np.float32)
    if emb.size == 0:
        emb = predictor.extract_embedding(sequence_np, is_normalized=False)
    saved = runtime.personalization_manager.save_sample(
        gloss=gloss,
        sequence=sequence_np,
        embedding=emb,
        quality=quality,
        user_id=uid,
    )
    state = runtime.personalization_manager.get_model_state(uid)
    state["enabled"] = True
    state["last_updated"] = datetime.now(UTC).isoformat()
    with open(runtime.personalization_manager._model_state_path(uid), "w") as f:
        json.dump(state, f, indent=2)
    return {
        "accepted": True,
        "gloss": gloss,
        "in_base_vocab": gloss in predictor.class_names,
        "sample": saved,
        "learned": saved["total_samples"] >= runtime.personalization_manager.config.min_samples_required,
        "quality": quality,
    }


@router.delete("/api/personalization/sign/{gloss}")
async def personalization_forget(gloss: str, user_id: str = Query("default")):
    uid = safe_user_id(user_id)
    return runtime.personalization_manager.forget_sign(gloss.strip().upper(), uid)


@router.delete("/api/personalization")
async def personalization_reset(user_id: str = Query("default")):
    uid = safe_user_id(user_id)
    remove_dir = uid != runtime.personalization_manager.default_user
    return runtime.personalization_manager.delete_all_personalization(uid, remove_user_dir=remove_dir)
