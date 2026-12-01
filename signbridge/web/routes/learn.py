"""Learning endpoints: sign demonstrations, the 3D dictionary and practice suggestions."""

import json
import logging
import random
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from signbridge.web import runtime
from signbridge.web.config import VIDEOS_DIR

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/api/demonstration/{gloss}")
async def get_demonstration(gloss: str):
    """Get ASL Citizen dataset demonstration video details for a given gloss."""
    predictor = runtime.get_predictor()
    runtime.init_dataset_mappings()

    gloss_upper = gloss.strip().upper()
    if gloss_upper not in predictor.class_names:
        raise HTTPException(status_code=404, detail=f"Gloss '{gloss}' not in model vocabulary")

    videos = runtime.gloss_to_videos.get(gloss_upper, [])
    if not videos:
        return {
            "gloss": gloss_upper,
            "has_demonstration": False,
            "message": "No demonstration video available for this sign yet.",
            "video_url": None,
        }

    demo_video = videos[0]

    return {
        "gloss": gloss_upper,
        "has_demonstration": True,
        "video_filename": demo_video,
        "video_url": f"/api/video/{demo_video}",
        "total_available_examples": len(videos),
        "tier": "High Precision" if gloss_upper in runtime.elite_glosses else "Standard",
    }


@router.api_route("/api/video/{filename}", methods=["GET", "HEAD"])
async def stream_video(filename: str):
    """Stream ASL Citizen dataset video file for learning demonstration."""
    video_path = VIDEOS_DIR / Path(filename).name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video asset not found")
    return FileResponse(path=video_path, media_type="video/mp4", filename=video_path.name)


@router.get("/api/teach-me")
async def teach_me_something():
    """🎲 Randomly pick a high-quality sign for the user to learn."""
    runtime.init_dataset_mappings()
    predictor = runtime.get_predictor()

    known = set(predictor.class_names)
    # Only suggest signs the model can actually recognise
    pool = [g for g in (runtime.elite_glosses or runtime.demo_ready_glosses) if g in known] or list(
        predictor.class_names
    )
    selected_gloss = random.choice(pool)

    return await get_demonstration(selected_gloss)


@router.get("/api/dictionary/sign/{gloss:path}")
async def get_dictionary_sign(gloss: str):
    """Return 32-frame 3D landmark sequence & anatomical signing guide for any of 2,731 glosses."""
    predictor = runtime.get_predictor()
    runtime.init_dataset_mappings()
    gloss_upper = gloss.strip().upper()
    if gloss_upper not in predictor.class_names:
        raise HTTPException(status_code=404, detail=f"Gloss '{gloss}' not in model vocabulary")

    cache = runtime.get_dictionary_cache()
    if cache is None or gloss_upper not in cache["index"]:
        raise HTTPException(status_code=404, detail=f"3D exemplar cache unavailable for '{gloss_upper}'")

    ci = cache["index"][gloss_upper]
    frames_arr = np.round(cache["frames"][ci].astype(np.float32), 4)
    steps = json.loads(str(cache["steps_json"][ci]))
    videos = runtime.gloss_to_videos.get(gloss_upper, [])

    return {
        "gloss": gloss_upper,
        "tier": "High Precision" if gloss_upper in runtime.elite_glosses else "Standard",
        "video_count": len(videos),
        "video_url": f"/api/video/{videos[0]}" if videos else None,
        "two_hand": bool(cache["two_hand"][ci]),
        "handshape": str(cache["handshapes"][ci]),
        "steps": steps,
        "total_frames": int(frames_arr.shape[0]),
        "frames": frames_arr.tolist(),
    }
