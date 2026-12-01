"""Gloss-to-English translation and speech synthesis endpoints."""

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from signbridge.web import runtime
from signbridge.web.inference import translate_gloss_sequence
from signbridge.web.schemas import NLPSmoothRequest, TTSRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/nlp/smooth")
async def nlp_smooth_endpoint(req: NLPSmoothRequest):
    """
    NLP Gloss-to-English translation endpoint with Top-K hypothesis disambiguation
    and ASL grammar ordering.
    """
    raw_glosses = req.glosses
    if not raw_glosses:
        return JSONResponse(content={"english": "", "glosses": [], "latency_ms": 0.0, "engine": "None"})

    return JSONResponse(
        content=translate_gloss_sequence(
            raw_glosses,
            hypotheses=req.hypotheses,
            non_manual=req.non_manual,
        )
    )


@router.post("/api/tts/speak")
async def tts_speak_endpoint(req: TTSRequest):
    """
    Kokoro ONNX TTS endpoint. Synthesizes input text to speech.
    """
    res = runtime.tts_service.speak(req.text, req.voice)
    return JSONResponse(content=res)


@router.get("/api/tts/status")
async def tts_status_endpoint():
    """
    Returns current Kokoro TTS status.
    """
    return JSONResponse(content=runtime.tts_service.get_status())


@router.post("/api/tts/stop")
async def tts_stop_endpoint():
    """
    Stops active playback and clears pending speech queue.
    """
    runtime.tts_service.stop()
    return JSONResponse(content={"status": "stopped", "message": "Playback stopped and queue cleared"})
