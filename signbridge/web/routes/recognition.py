"""Recognition endpoints: isolated signs, continuous signing, fingerspelling and video files."""

import logging
import platform
import shutil
import tempfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from signbridge.web import config, runtime
from signbridge.web.config import ALLOWED_VIDEO_SUFFIXES, CONTINUOUS_MIN_CONF
from signbridge.web.inference import (
    apply_personalization_override,
    build_prediction_diagnostics,
    internal_error,
    make_continuous_predict_fn,
    predict_with_vocabulary,
    safe_user_id,
    translate_gloss_sequence,
)
from signbridge.web.schemas import (
    ContinuousFinalizeRequest,
    ContinuousResetRequest,
    ContinuousStreamRequest,
    DiagnosticSequenceRequest,
    FingerspellingRequest,
    FlatSequenceRequest,
    SequenceRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/predict/sequence")
async def predict_sequence_endpoint(request: SequenceRequest | FlatSequenceRequest):
    """
    Run inference on live camera landmark sequence.
    Sequence is validated, normalized via official normalize_sequence(), and classified.
    """
    try:
        predictor = runtime.get_predictor(request.model_variant)
        import numpy as np

        sequence_np = np.array(request.sequence, dtype=np.float32)
        top_k = request.top_k or 5

        if sequence_np.ndim not in (2, 3):
            raise HTTPException(status_code=400, detail=f"Invalid sequence array dimensions: {sequence_np.ndim}")

        # Ensure (T, 42, 3) shape
        if sequence_np.ndim == 2 and sequence_np.shape[1] == 126:
            sequence_np = sequence_np.reshape(sequence_np.shape[0], 42, 3)

        if sequence_np.shape[1:] != (42, 3):
            raise HTTPException(
                status_code=400, detail=f"Expected shape (T, 42, 3) or (T, 126), got {sequence_np.shape}"
            )

        result = predict_with_vocabulary(predictor, sequence_np, top_k, request.vocabulary)
        apply_personalization_override(result, sequence_np, request.user_id, request.personalization_enabled)
        if request.diagnostic:
            result["diagnostics"] = build_prediction_diagnostics(
                sequence_np,
                result,
                mode=request.mode,
                window_number=request.window_number,
                hand_stats=request.hand_stats,
                model_variant=request.model_variant,
            )
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        raise internal_error("Sequence prediction", e) from e


@router.post("/api/continuous/stream")
async def continuous_stream_endpoint(req: ContinuousStreamRequest):
    """Stream incremental webcam frames through the kinematic stroke segmenter and CSLR decoder."""
    try:
        sess_id = safe_user_id(req.session_id)
        arr = np.asarray(req.frames, dtype=np.float32)
        if arr.size == 0:
            raise HTTPException(status_code=400, detail="frames must be non-empty")
        if arr.ndim == 2 and arr.shape == (42, 3):
            arr = arr[None, :, :]
        elif arr.ndim == 2 and arr.shape[1] == 126:
            arr = arr.reshape(arr.shape[0], 42, 3)
        if arr.ndim != 3 or arr.shape[1:] != (42, 3):
            raise HTTPException(status_code=400, detail=f"Expected (N, 42, 3) frames, got {arr.shape}")

        predictor = runtime.get_predictor(req.model_variant)
        predict_fn = make_continuous_predict_fn(predictor, req.user_id, req.personalization_enabled, req.vocabulary)
        state = runtime.continuous_manager.push_frames(
            session_id=sess_id,
            frames=arr,
            predict_fn=predict_fn,
            timestamps_ms=req.timestamps_ms,
            auto_finalize_on_pause=req.auto_finalize_on_pause,
            top_k=req.top_k,
            min_conf=CONTINUOUS_MIN_CONF.get(req.vocabulary, 0.18),
        )
        if state.get("finalized_utterance") and req.auto_translate_on_pause:
            fin = state["finalized_utterance"]
            fin["translation"] = translate_gloss_sequence(
                fin.get("glosses", []),
                hypotheses=fin.get("hypotheses"),
            )
        return JSONResponse(content=state)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error("Continuous stream", e) from e


@router.post("/api/continuous/finalize")
async def continuous_finalize_endpoint(req: ContinuousFinalizeRequest):
    """Flush pending active stroke and finalize the current continuous utterance."""
    try:
        sess_id = safe_user_id(req.session_id)
        predictor = runtime.get_predictor(req.model_variant)
        predict_fn = make_continuous_predict_fn(predictor, req.user_id, req.personalization_enabled, req.vocabulary)
        out = runtime.continuous_manager.finalize(sess_id, predict_fn=predict_fn, clear_after=req.clear_after)
        if req.translate and out.get("glosses"):
            out["translation"] = translate_gloss_sequence(
                out.get("glosses", []),
                hypotheses=out.get("hypotheses"),
            )
        return JSONResponse(content=out)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error("Continuous finalize", e) from e


@router.post("/api/continuous/reset")
async def continuous_reset_endpoint(req: ContinuousResetRequest):
    """Reset the continuous CSLR streaming buffer and active glosses."""
    sess_id = safe_user_id(req.session_id)
    runtime.continuous_manager.reset(sess_id)
    return JSONResponse(content={"session_id": sess_id, "status": "reset"})


@router.post("/api/fingerspelling/predict")
async def predict_fingerspelling_endpoint(request: FingerspellingRequest):
    """
    Run continuous ASL fingerspelling recognition on streaming landmark sequence.
    Powered by Squeezeformer/LiteRT on Apple Silicon M2 Pro.
    """
    try:
        engine = runtime.get_fingerspelling_engine()
        result = engine.predict(
            sequence=request.sequence,
            min_char_prob=request.min_char_prob or 0.25,
            target_len=request.target_len or 64,
        )
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Fingerspelling prediction failure: {e}", exc_info=True)
        raise internal_error("Fingerspelling prediction", e) from e


@router.get("/api/fingerspelling/status")
async def fingerspelling_status_endpoint():
    """Return fingerspelling model runtime info and checkpoint status."""
    try:
        engine = runtime.get_fingerspelling_engine()
        return {
            "status": "ready",
            "model": engine.weights_path.name,
            "architecture": "ASL Alphabet Landmark MLP (63->128->26) + Isotropic BBox Norm",
            "device": runtime.detect_hardware_device() or platform.machine(),
            "vocab_size": 26,
            "num_landmarks": 21,
            "num_features": 63,
            "weights_verified": engine.weights_path.exists(),
        }
    except Exception as e:
        logger.warning("Fingerspelling engine unavailable: %s", e)
        return {
            "status": "error",
            "error": "Fingerspelling engine unavailable",
        }


@router.post("/api/diagnostic/predict")
async def diagnostic_predict_endpoint(request: DiagnosticSequenceRequest):
    """
    Diagnostic prediction endpoint that logs raw model behavior.
    Returns comprehensive diagnostic data including:
    1. Raw model predictions (Top-5)
    2. Active frame statistics
    3. Filtering outcomes
    4. Timestamp for temporal analysis
    """

    import numpy as np

    try:
        predictor = runtime.get_predictor(request.model_variant)
        seq_np = np.array(request.sequence, dtype=np.float32)

        # Basic shape validation
        if seq_np.ndim != 3 or seq_np.shape[1:] != (42, 3):
            raise HTTPException(status_code=400, detail=f"Expected shape (T, 42, 3), got {seq_np.shape}")

        T = seq_np.shape[0]

        # Run inference to get raw predictions
        result = predictor.predict_sequence(seq_np, is_normalized=False, top_k=5)
        diagnostics = build_prediction_diagnostics(
            seq_np,
            result,
            mode=request.mode,
            window_number=request.window_number,
            hand_stats=request.hand_stats,
            model_variant=request.model_variant,
        )
        top1_class = diagnostics["raw_predictions"]["top1"]["class"]
        top1_confidence = diagnostics["raw_predictions"]["top1"]["confidence"]
        total_active_frames = diagnostics["frame_stats"]["active_frames"]
        zero_frame_percentage = diagnostics["frame_stats"]["zero_frame_percentage"]
        filters = diagnostics["filter_analysis"]
        passes_filter = filters["would_pass_filter"]
        passed = (
            "C+M"
            if passes_filter
            else "C"
            if filters["passes_confidence"]
            else "M"
            if filters["passes_margin"]
            else "none"
        )
        logger.info(
            "Diagnostic [%s] window #%s: top-1 %s @ %.2f%%, active frames %d/%d (%.1f%% zero), filter %s (%s)",
            request.mode,
            request.window_number,
            top1_class,
            top1_confidence,
            total_active_frames,
            T,
            zero_frame_percentage,
            passes_filter,
            passed,
        )

        # Combine with original result
        combined_result = result.copy()
        combined_result["diagnostics"] = diagnostics

        return JSONResponse(content=combined_result)

    except HTTPException:
        raise
    except Exception as e:
        raise internal_error("Diagnostic prediction", e) from e


@router.post("/api/predict/video")
async def predict_video_endpoint(
    file: UploadFile = File(...),
    top_k: int = Form(5, ge=1, le=20),
    model_variant: str = Form("production_exp13", max_length=64),
):
    """Run inference on uploaded video file."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    temp_dir = tempfile.mkdtemp()
    # Never build paths from the client-supplied filename.
    temp_video_path = Path(temp_dir) / f"upload{suffix}"

    try:
        written = 0
        with open(temp_video_path, "wb") as buffer:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 50 MB limit")
                buffer.write(chunk)

        predictor = runtime.get_predictor(model_variant)
        result = predictor.predict_video(temp_video_path, top_k=top_k)
        result["filename"] = Path(file.filename).name
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except RuntimeError as e:
        logger.warning("Video inference unavailable: %s", e)
        raise HTTPException(status_code=501, detail="Video inference is not available on this server") from e
    except Exception as e:
        raise internal_error("Video processing", e) from e

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
