"""Service information: health, model classes and recognition vocabularies."""

import logging

from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse, JSONResponse

from signbridge.inference.vocabulary import class_names_of, conversation_glosses, demo_glosses
from signbridge.web import runtime
from signbridge.web.config import MODEL_CHECKPOINTS, PROJECT_ROOT, TEMPLATES_DIR

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>SignBridge API Running</h1>")
    with open(index_path, encoding="utf-8") as f:
        content = f.read()
    return HTMLResponse(content=content)


@router.get("/api/health")
async def health_check():
    predictor = runtime.get_predictor()
    runtime.init_dataset_mappings()
    fs_weights = PROJECT_ROOT / "trained_models" / "fingerspelling" / "asl_alphabet_weights.npz"
    onnx_ready = runtime.use_onnx_backend() and runtime.onnx_ensemble_available()
    return {
        "status": "healthy",
        "device": str(predictor.device),
        "hardware_device": runtime.detect_hardware_device(),
        "engine": "onnxruntime" if str(predictor.device).startswith("onnx") else "pytorch",
        "num_classes": len(predictor.class_names),
        "total_videos_mapped": len(runtime.gloss_to_videos),
        "fingerspelling_ready": fs_weights.exists(),
        "evaluation_metrics": runtime.load_evaluation_metrics(),
        "model_variants": {
            name: (
                path.exists()
                or (onnx_ready and name in ("production_exp13", "production_v2", "exp16_conformer", "exp17_bigru"))
            )
            for name, path in MODEL_CHECKPOINTS.items()
        },
    }


@router.get("/api/classes")
async def get_all_classes():
    """Return complete list of supported ASL gloss classes."""
    predictor = runtime.get_predictor()
    return {"count": len(predictor.class_names), "classes": predictor.class_names}


@router.get("/api/vocabulary/conversation")
async def conversation_vocabulary_endpoint():
    """Everyday signs used by Conversation mode (live recognition restricted to these)."""
    predictor = runtime.get_predictor()
    glosses = sorted(conversation_glosses(class_names_of(predictor)))
    return JSONResponse(content={"count": len(glosses), "glosses": glosses})


@router.get("/api/vocabulary/demo")
async def demo_vocabulary_endpoint():
    """Most reliable everyday signs used by Demo mode (live recognition restricted to these)."""
    predictor = runtime.get_predictor()
    glosses = sorted(demo_glosses(class_names_of(predictor)))
    return JSONResponse(content={"count": len(glosses), "glosses": glosses})


@router.get("/api/vocabulary")
async def get_vocabulary(
    q: str | None = Query(None, description="Search query string"),
    limit: int = Query(60, ge=1, le=10000),
    category: str | None = Query(None, description="Filter by category (elite, demo, one_hand, two_hand, all)"),
):
    """Browse or search supported sign vocabulary."""
    predictor = runtime.get_predictor("production_exp13")
    runtime.init_dataset_mappings()
    dict_cache = runtime.get_dictionary_cache()

    glosses = predictor.class_names
    query = (q or "").strip().upper()

    if query:
        glosses = [g for g in glosses if query in g]

    if category == "elite" and runtime.elite_glosses:
        glosses = [g for g in glosses if g in runtime.elite_glosses]
    elif category == "demo" and runtime.demo_ready_glosses:
        glosses = [g for g in glosses if g in runtime.demo_ready_glosses]
    elif category in ("two_hand", "one_hand") and dict_cache is not None:
        want_two = category == "two_hand"
        idx_map = dict_cache["index"]
        th_arr = dict_cache["two_hand"]
        glosses = [g for g in glosses if (g in idx_map and bool(th_arr[idx_map[g]]) == want_two)]

    glosses_slice = glosses[:limit]

    items = []
    for g in glosses_slice:
        video_count = len(runtime.gloss_to_videos.get(g, []))
        is_elite = g in runtime.elite_glosses
        is_demo = g in runtime.demo_ready_glosses
        tier = "High Precision" if is_elite else ("Verified Demo" if is_demo else "Standard")
        two_hand = False
        handshape = ""
        if dict_cache is not None and g in dict_cache["index"]:
            ci = dict_cache["index"][g]
            two_hand = bool(dict_cache["two_hand"][ci])
            handshape = str(dict_cache["handshapes"][ci])

        items.append(
            {
                "gloss": g,
                "video_count": video_count,
                "has_demonstration": video_count > 0,
                "tier": tier,
                "two_hand": two_hand,
                "handshape": handshape,
            }
        )

    return {
        "total_matches": len(glosses),
        "returned": len(items),
        "items": items,
    }


@router.get("/api/pipeline/status")
async def pipeline_status_endpoint():
    """
    Returns real status of Groq AI, Qwen, and Kokoro TTS services.
    """
    return JSONResponse(
        content={
            "groq": {
                "available": runtime.groq_service.is_available(),
                "model": runtime.groq_service.model_name,
                "api_key_configured": bool(runtime.groq_service.api_key),
                "engine": "Groq Cloud AI",
            },
            "qwen": {
                "available": runtime.qwen_service.is_available(),
                "model": runtime.qwen_service.model_name,
                "device": runtime.qwen_service.device,
                "engine": "Direct PyTorch/Transformers",
            },
            "tts": runtime.tts_service.get_status(),
        }
    )
