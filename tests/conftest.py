"""Shared pytest configuration.

Model weights are not committed to git (the repository must stay small). Tests that
exercise real checkpoints are skipped with a clear reason when the weights are absent,
so a fresh clone and CI still run the full weight-free suite (API validation, security,
vocabulary, continuous-session logic) instead of failing on missing files.
"""

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINED = PROJECT_ROOT / "trained_models"

REQUIRED_ARTIFACTS = {
    "model": [
        TRAINED / "best_gru_normalized.pth",
        TRAINED / "full_2731" / "exp16_kinematic_conformer" / "best_model.pth",
    ],
    "onnx": [TRAINED / "full_2731" / "ensemble_v2" / "exp16.onnx"],
    "tts": [TRAINED / "tts" / "kokoro-v0_19.onnx"],
    # Parity checks compare against the ASL Citizen test split (~46 GB dataset, not in git)
    "dataset": [
        TRAINED / "best_gru_normalized.pth",
        PROJECT_ROOT / "dataset" / "ASL_Citizen" / "splits" / "test.csv",
    ],
}

# Test modules / classes that need real model artifacts, mapped to the artifact group.
WEIGHT_DEPENDENT = {
    "test_api_continuous.py": "model",
    "test_pipeline_parity.py": "dataset",
    "test_onnx_ensemble_v2.py": "onnx",
    "test_real_pipeline.py": "tts",
    "test_vocabulary.py::TestConversationModeApi": "model",
}


def _missing(group: str) -> list:
    return [p for p in REQUIRED_ARTIFACTS[group] if not p.exists()]


def pytest_collection_modifyitems(config, items):
    for item in items:
        for pattern, group in WEIGHT_DEPENDENT.items():
            if pattern in item.nodeid:
                missing = _missing(group)
                if missing:
                    rel = ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing)
                    item.add_marker(pytest.mark.skip(reason=f"model weights or dataset not present: {rel}"))
                break
