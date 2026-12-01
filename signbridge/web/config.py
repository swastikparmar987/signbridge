"""Paths, limits and model locations used across the SignBridge API."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


PRODUCTION_CHECKPOINT = PROJECT_ROOT / "trained_models" / "production" / "best_model.pth"


EXP17_CHECKPOINT = PROJECT_ROOT / "trained_models" / "full_2731" / "exp17_pyramid_bigru" / "best_model.pth"


EXP16_CHECKPOINT = PROJECT_ROOT / "trained_models" / "full_2731" / "exp16_kinematic_conformer" / "best_model.pth"


ENSEMBLE_CONFIG_PATH = PROJECT_ROOT / "trained_models" / "full_2731" / "ensemble_v2" / "ensemble_config.json"


EXP13_CHECKPOINT = PROJECT_ROOT / "trained_models" / "full_2731" / "exp13_arcface035_skeletonwarp" / "best_model.pth"


EXP11_CHECKPOINT = PROJECT_ROOT / "trained_models" / "full_2731" / "exp11_adapter_velocity" / "best_model.pth"


EXP9_CHECKPOINT = PROJECT_ROOT / "trained_models" / "full_2731" / "exp9_true_arcface" / "best_model.pth"


FALLBACK_CHECKPOINT = PROJECT_ROOT / "trained_models" / "best_gru_normalized.pth"


DEFAULT_CHECKPOINT = PRODUCTION_CHECKPOINT if PRODUCTION_CHECKPOINT.exists() else FALLBACK_CHECKPOINT


VIDEOS_DIR = PROJECT_ROOT / "dataset" / "ASL_Citizen" / "videos"


SPLITS_DIR = PROJECT_ROOT / "dataset" / "ASL_Citizen" / "splits"


STATIC_DIR = Path(__file__).resolve().parent / "static"


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3099",
    "https://signbridge-ebon.vercel.app",
)


def cors_origins() -> list[str]:
    """Allowed browser origins; override with a comma-separated SIGNBRIDGE_CORS_ORIGINS."""
    raw = os.environ.get("SIGNBRIDGE_CORS_ORIGINS", "")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".avi", ".m4v"}


MAX_SEQUENCE_FRAMES = 512


ASSETS_DIR = STATIC_DIR / "assets"


MODEL_CHECKPOINTS = {
    "production_exp13": PRODUCTION_CHECKPOINT,
    "production_v2": ENSEMBLE_CONFIG_PATH,
    "exp16_conformer": EXP16_CHECKPOINT,
    "exp17_bigru": EXP17_CHECKPOINT,
    "legacy_exp14c": PRODUCTION_CHECKPOINT,
    "production_exp7": PRODUCTION_CHECKPOINT,
    "candidate_exp13": EXP13_CHECKPOINT,
    "candidate_exp11": EXP11_CHECKPOINT,
    "candidate_exp9": EXP9_CHECKPOINT,
    "demo_50": PROJECT_ROOT / "trained_models" / "demo_50" / "exp3_augmented" / "best_model.pth",
}


# Live decoder commit threshold (fraction) per vocabulary: smaller vocabularies can afford a
# stricter bar, which stops idle/transition motion from being committed as words.
CONTINUOUS_MIN_CONF = {"full": 0.18, "conversation": 0.35, "demo": 0.55}
