"""Process-wide state: loaded models, dataset index, caches and service singletons."""

import csv
import json
import logging
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from signbridge.continuous.session import ContinuousCSLRSessionManager
from signbridge.inference.onnx_predictor import KinematicEnsembleONNXPredictor
from signbridge.language.groq_service import GroqLanguageService
from signbridge.language.qwen_service import QwenLanguageService
from signbridge.personalization.manager import PersonalizationManager
from signbridge.personalization.router import PersonalizationRouter
from signbridge.tts.service import KokoroTTSService
from signbridge.web.config import (
    DEFAULT_CHECKPOINT,
    ENSEMBLE_CONFIG_PATH,
    EXP13_CHECKPOINT,
    EXP16_CHECKPOINT,
    MODEL_CHECKPOINTS,
    PRODUCTION_CHECKPOINT,
    PROJECT_ROOT,
    SPLITS_DIR,
)

try:
    import torch as _torch  # noqa: F401

    from signbridge.inference.predictor import EnsemblePredictor, SignBridgePredictor

    _TORCH_AVAILABLE = True
except ImportError:
    EnsemblePredictor = Any  # type: ignore[misc,assignment]
    SignBridgePredictor = Any  # type: ignore[misc,assignment]
    _TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

_predictors: dict[str, Any] = {}


gloss_to_videos: dict[str, list[str]] = {}


demo_ready_glosses: set = set()


elite_glosses: set = set()


personalization_manager = PersonalizationManager(data_dir=PROJECT_ROOT / "data" / "personalization")


personalization_manager.set_config(personalization_manager.config)


personalization_router = PersonalizationRouter(personalization_manager)


groq_service = GroqLanguageService()


qwen_service = QwenLanguageService()


tts_service = KokoroTTSService()


continuous_manager = ContinuousCSLRSessionManager()


def use_onnx_backend() -> bool:
    force_onnx = os.environ.get("SIGNBRIDGE_USE_ONNX", "").strip().lower() in {"1", "true", "yes"}
    return force_onnx or not _TORCH_AVAILABLE


def onnx_ensemble_available() -> bool:
    onnx_dirs = [ENSEMBLE_CONFIG_PATH.parent, PROJECT_ROOT / "trained_models" / "onnx_v2"]
    names = ("exp16.onnx", "exp17.onnx", "exp16.int8.onnx", "exp17.int8.onnx")
    return any((d / fn).exists() for d in onnx_dirs for fn in names)


def _load_onnx_ensemble() -> KinematicEnsembleONNXPredictor | None:
    onnx_dir = ENSEMBLE_CONFIG_PATH.parent
    names = ("exp16.onnx", "exp17.onnx", "exp16.int8.onnx", "exp17.int8.onnx")
    if not any((onnx_dir / fn).exists() for fn in names):
        alt_dir = PROJECT_ROOT / "trained_models" / "onnx_v2"
        if any((alt_dir / fn).exists() for fn in names):
            onnx_dir = alt_dir
    return KinematicEnsembleONNXPredictor(
        ensemble_config_path=ENSEMBLE_CONFIG_PATH,
        onnx_dir=onnx_dir,
    )


def _load_ensemble_from_config(cfg_path: Path):
    if use_onnx_backend():
        return _load_onnx_ensemble()
    cfg = json.loads(cfg_path.read_text())
    members = []
    temps = []
    for entry in cfg.get("members", []):
        ckpt_p = Path(entry["checkpoint"])
        if not ckpt_p.is_absolute():
            ckpt_p = PROJECT_ROOT / ckpt_p
        if not ckpt_p.exists():
            continue
        w = float(entry.get("weight", 1.0))
        if w <= 0.0:
            continue
        members.append((SignBridgePredictor(checkpoint_path=ckpt_p, ood_threshold=cfg.get("ood_threshold")), w))
        temps.append(float(entry.get("temperature", 1.0)))
    if not members:
        return None
    if len(members) == 1:
        return members[0][0]
    return EnsemblePredictor(
        members,
        temperatures=temps,
        ood_threshold=cfg.get("ood_threshold"),
    )


def get_predictor(model_variant: str = "production_exp13") -> Any:
    if model_variant not in MODEL_CHECKPOINTS:
        model_variant = "production_exp13"
    if model_variant in _predictors:
        return _predictors[model_variant]

    if use_onnx_backend() and onnx_ensemble_available():
        try:
            ens_onnx = _load_onnx_ensemble()
            if ens_onnx is not None:
                _predictors[model_variant] = ens_onnx
                return ens_onnx
        except Exception as e:
            logger.warning(f"Failed loading ONNX ensemble_v2: {e}")
            if not _TORCH_AVAILABLE:
                raise

    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed and Ensemble V2 ONNX weights could not be loaded.")

    # Route production_exp13 / production_v2 through promoted ensemble_v2 when ready
    if model_variant in ("production_exp13", "production_v2") and ENSEMBLE_CONFIG_PATH.exists():
        try:
            cfg = json.loads(ENSEMBLE_CONFIG_PATH.read_text())
            if cfg.get("promoted", False):
                ens = _load_ensemble_from_config(ENSEMBLE_CONFIG_PATH)
                if ens is not None:
                    _predictors[model_variant] = ens
                    return ens
        except Exception as e:
            logger.warning(f"Failed loading ensemble_v2 config, falling back cleanly: {e}")

    checkpoint = MODEL_CHECKPOINTS[model_variant]
    if checkpoint == ENSEMBLE_CONFIG_PATH:
        checkpoint = EXP16_CHECKPOINT if EXP16_CHECKPOINT.exists() else DEFAULT_CHECKPOINT
    elif not checkpoint.exists():
        checkpoint = DEFAULT_CHECKPOINT
    _predictors[model_variant] = SignBridgePredictor(checkpoint_path=checkpoint)
    return _predictors[model_variant]


def _read_csv_col(path: Path, col: str) -> list[str]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [str(row[col]).strip() for row in csv.DictReader(f) if row.get(col)]


def init_dataset_mappings():
    global gloss_to_videos, demo_ready_glosses, elite_glosses
    if gloss_to_videos:
        return

    for split in ["train.csv", "val.csv", "test.csv"]:
        csv_path = SPLITS_DIR / split
        if not csv_path.exists():
            continue
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                g = (row.get("Gloss") or "").strip().upper()
                vf = (row.get("Video file") or "").strip()
                if g and vf:
                    gloss_to_videos.setdefault(g, []).append(vf)

    demo_ready_glosses = {g.upper() for g in _read_csv_col(PROJECT_ROOT / "signbridge_final_demo_glosses.csv", "Gloss")}
    elite_glosses = {g.upper() for g in _read_csv_col(PROJECT_ROOT / "signbridge_elite_glosses.csv", "Gloss")}


def warm_up() -> None:
    """Load the model and dataset index once at startup so the first request is fast."""
    try:
        init_dataset_mappings()
        predictor = get_predictor()
        logger.info("SignBridge loaded %d glosses and the dataset video mapping.", len(predictor.class_names))
    except Exception as e:
        logger.warning("Startup warm-up skipped: %s", e)


_cached_hardware_device: str | None = None


_hardware_checked: bool = False


def detect_hardware_device() -> str | None:
    """Read local hardware compute/chip identifier without inventing values."""
    global _cached_hardware_device, _hardware_checked
    if _hardware_checked:
        return _cached_hardware_device
    _hardware_checked = True
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            if out:
                _cached_hardware_device = out.removeprefix("Apple ").strip()
                return _cached_hardware_device
        proc = platform.processor().strip()
        if proc:
            _cached_hardware_device = proc
    except Exception:
        _cached_hardware_device = None
    return _cached_hardware_device


def load_evaluation_metrics() -> dict[str, Any]:
    """Load verified held-out evaluation metrics from saved experiment artifacts."""
    metrics: dict[str, Any] = {}
    exp13_eval_path = EXP13_CHECKPOINT.parent / "eval_results.json"
    if exp13_eval_path.exists():
        try:
            with open(exp13_eval_path, encoding="utf-8") as f:
                exp13_data = json.load(f)
            metrics["exp13"] = {
                "experiment": exp13_data.get("experiment", "exp13_arcface035_skeletonwarp"),
                "top1_accuracy": round(float(exp13_data["test_top1_accuracy"]), 2),
                "top3_accuracy": round(float(exp13_data.get("test_top3_accuracy", 0.0)), 2),
                "top5_accuracy": round(float(exp13_data["test_top5_accuracy"]), 2),
            }
        except Exception:
            pass

    prod_meta_path = PRODUCTION_CHECKPOINT.parent / "model_metadata.json"
    if prod_meta_path.exists():
        try:
            with open(prod_meta_path, encoding="utf-8") as f:
                prod_meta = json.load(f)
            test_m = prod_meta.get("test_metrics", {})
            metrics["production"] = {
                "experiment": prod_meta.get("source_experiment", "production"),
                "top1_accuracy": round(float(test_m["test_top1_accuracy"]), 2)
                if "test_top1_accuracy" in test_m
                else None,
                "top5_accuracy": round(float(test_m["test_top5_accuracy"]), 2)
                if "test_top5_accuracy" in test_m
                else None,
            }
        except Exception:
            pass

    if ENSEMBLE_CONFIG_PATH.exists():
        try:
            cfg = json.loads(ENSEMBLE_CONFIG_PATH.read_text(encoding="utf-8"))
            tsum = cfg.get("test_summary", {})
            if cfg.get("promoted") and "test_top1" in tsum:
                metrics["production"] = {
                    "experiment": cfg.get("version", "ensemble_v2_kinematic_476"),
                    "top1_accuracy": round(float(tsum["test_top1"]), 2),
                    "top3_accuracy": round(float(tsum.get("test_top3", 0.0)), 2),
                    "top5_accuracy": round(float(tsum["test_top5"]), 2),
                    "macro_f1": round(float(tsum.get("test_macro_f1", 0.0)), 2),
                    "mirrored_2k_top1": round(float(tsum.get("mirrored_2k_top1", 0.0)), 2),
                    "ood_auroc": round(float(tsum.get("ood_auroc", 0.0)), 5),
                }
        except Exception:
            pass
    return metrics


_dictionary_cache: dict[str, Any] | None = None


def get_dictionary_cache() -> dict[str, Any] | None:
    """Lazily load precomputed 2,731-gloss 3D hand exemplar cache."""
    global _dictionary_cache
    if _dictionary_cache is not None:
        return _dictionary_cache
    npz_path = PROJECT_ROOT / "data" / "dictionary_exemplars_32.npz"
    if not npz_path.exists():
        return None
    with np.load(npz_path, allow_pickle=True) as raw:
        names = [str(g).upper() for g in raw["class_names"].tolist()]
        frames_arr = raw["frames"]
        frames = frames_arr if frames_arr.dtype == np.float16 else frames_arr.astype(np.float16)
        _dictionary_cache = {
            "index": {g: i for i, g in enumerate(names)},
            "frames": frames,
            "two_hand": raw["two_hand"],
            "handshapes": raw["handshapes"],
            "steps_json": raw["steps_json"],
        }
    return _dictionary_cache


# ASL Fingerspelling Recognition Endpoints (Google ASLFR)
_fingerspelling_engine = None


def get_fingerspelling_engine():
    global _fingerspelling_engine
    if _fingerspelling_engine is None:
        from signbridge.fingerspelling.engine import FingerspellingEngine

        _fingerspelling_engine = FingerspellingEngine()
    return _fingerspelling_engine
