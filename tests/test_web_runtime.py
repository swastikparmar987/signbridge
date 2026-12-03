"""Process-wide runtime helpers: backend selection, model loading fallbacks, dataset index and caches.

Paths and globals are redirected with monkeypatch, which restores them after each test.
"""

import json
import subprocess

import numpy as np
import pytest

from signbridge.web import runtime


class FakePredictor:
    class_names = ["HELLO", "YES"]


@pytest.fixture
def no_predictors(monkeypatch):
    monkeypatch.setattr(runtime, "_predictors", {})


# --------------------------------------------------------------------------- backend selection


@pytest.mark.parametrize("value", ["1", "true", "YES", " yes "])
def test_onnx_backend_can_be_forced_by_env(monkeypatch, value):
    monkeypatch.setenv("SIGNBRIDGE_USE_ONNX", value)
    monkeypatch.setattr(runtime, "_TORCH_AVAILABLE", True)
    assert runtime.use_onnx_backend() is True


def test_onnx_backend_is_used_when_torch_is_missing(monkeypatch):
    monkeypatch.delenv("SIGNBRIDGE_USE_ONNX", raising=False)
    monkeypatch.setattr(runtime, "_TORCH_AVAILABLE", False)
    assert runtime.use_onnx_backend() is True


def test_pytorch_backend_is_used_by_default_when_available(monkeypatch):
    monkeypatch.setenv("SIGNBRIDGE_USE_ONNX", "no")
    monkeypatch.setattr(runtime, "_TORCH_AVAILABLE", True)
    assert runtime.use_onnx_backend() is False


def test_onnx_ensemble_available_checks_both_model_folders(monkeypatch, tmp_path):
    primary = tmp_path / "ensemble_v2"
    primary.mkdir()
    monkeypatch.setattr(runtime, "ENSEMBLE_CONFIG_PATH", primary / "ensemble_config.json")
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path)
    assert runtime.onnx_ensemble_available() is False

    alt = tmp_path / "trained_models" / "onnx_v2"
    alt.mkdir(parents=True)
    (alt / "exp17.int8.onnx").write_bytes(b"")
    assert runtime.onnx_ensemble_available() is True


def test_onnx_ensemble_loader_falls_back_to_the_alternate_folder(monkeypatch, tmp_path):
    primary = tmp_path / "ensemble_v2"
    primary.mkdir()
    alt = tmp_path / "trained_models" / "onnx_v2"
    alt.mkdir(parents=True)
    (alt / "exp16.onnx").write_bytes(b"")
    seen = {}

    def fake_loader(ensemble_config_path, onnx_dir):
        seen["dir"] = onnx_dir
        return "ensemble"

    monkeypatch.setattr(runtime, "ENSEMBLE_CONFIG_PATH", primary / "ensemble_config.json")
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime, "KinematicEnsembleONNXPredictor", fake_loader)
    assert runtime._load_onnx_ensemble() == "ensemble"
    assert seen["dir"] == alt


# --------------------------------------------------------------------------- get_predictor


def test_get_predictor_loads_the_onnx_ensemble_once(monkeypatch, no_predictors):
    calls = []
    monkeypatch.setattr(runtime, "use_onnx_backend", lambda: True)
    monkeypatch.setattr(runtime, "onnx_ensemble_available", lambda: True)
    monkeypatch.setattr(runtime, "_load_onnx_ensemble", lambda: calls.append(1) or FakePredictor())

    first = runtime.get_predictor()
    second = runtime.get_predictor()
    assert first is second
    assert len(calls) == 1


def test_get_predictor_maps_unknown_variants_to_production(monkeypatch, no_predictors):
    sentinel = FakePredictor()
    runtime._predictors["production_exp13"] = sentinel
    assert runtime.get_predictor("not-a-model") is sentinel


def test_get_predictor_explains_when_no_backend_can_load(monkeypatch, no_predictors):
    monkeypatch.setattr(runtime, "use_onnx_backend", lambda: True)
    monkeypatch.setattr(runtime, "onnx_ensemble_available", lambda: False)
    monkeypatch.setattr(runtime, "_TORCH_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="PyTorch is not installed"):
        runtime.get_predictor()


def test_get_predictor_surfaces_onnx_failures_without_torch(monkeypatch, no_predictors):
    def broken():
        raise OSError("corrupt model file")

    monkeypatch.setattr(runtime, "use_onnx_backend", lambda: True)
    monkeypatch.setattr(runtime, "onnx_ensemble_available", lambda: True)
    monkeypatch.setattr(runtime, "_load_onnx_ensemble", broken)
    monkeypatch.setattr(runtime, "_TORCH_AVAILABLE", False)
    with pytest.raises(OSError, match="corrupt"):
        runtime.get_predictor()


def test_warm_up_never_crashes_startup(monkeypatch):
    def broken():
        raise RuntimeError("no weights")

    monkeypatch.setattr(runtime, "init_dataset_mappings", lambda: None)
    monkeypatch.setattr(runtime, "get_predictor", broken)
    runtime.warm_up()  # must not raise


def test_warm_up_loads_the_model_and_index(monkeypatch):
    called = []
    monkeypatch.setattr(runtime, "init_dataset_mappings", lambda: called.append("index"))
    monkeypatch.setattr(runtime, "get_predictor", lambda: called.append("model") or FakePredictor())
    runtime.warm_up()
    assert called == ["index", "model"]


# --------------------------------------------------------------------------- dataset index


def write_csv(path, header, rows):
    path.write_text("\n".join([",".join(header), *(",".join(r) for r in rows)]) + "\n", encoding="utf-8")


def test_read_csv_col(tmp_path):
    path = tmp_path / "glosses.csv"
    write_csv(path, ["Gloss", "Note"], [[" hello ", "a"], ["", "b"], ["yes", "c"]])
    assert runtime._read_csv_col(path, "Gloss") == ["hello", "yes"]
    assert runtime._read_csv_col(tmp_path / "missing.csv", "Gloss") == []


def test_init_dataset_mappings_indexes_videos_and_gloss_lists(monkeypatch, tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    write_csv(splits / "train.csv", ["Gloss", "Video file"], [["hello", "a.mp4"], ["HELLO", "b.mp4"], ["yes", ""]])
    write_csv(splits / "test.csv", ["Gloss", "Video file"], [["yes", "c.mp4"]])
    write_csv(tmp_path / "signbridge_final_demo_glosses.csv", ["Gloss"], [["hello"]])
    write_csv(tmp_path / "signbridge_elite_glosses.csv", ["Gloss"], [["yes"]])

    monkeypatch.setattr(runtime, "SPLITS_DIR", splits)
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime, "gloss_to_videos", {})
    monkeypatch.setattr(runtime, "demo_ready_glosses", set())
    monkeypatch.setattr(runtime, "elite_glosses", set())

    runtime.init_dataset_mappings()
    assert runtime.gloss_to_videos == {"HELLO": ["a.mp4", "b.mp4"], "YES": ["c.mp4"]}
    assert runtime.demo_ready_glosses == {"HELLO"}
    assert runtime.elite_glosses == {"YES"}


def test_init_dataset_mappings_runs_once(monkeypatch, tmp_path):
    existing = {"HELLO": ["a.mp4"]}
    monkeypatch.setattr(runtime, "gloss_to_videos", existing)
    monkeypatch.setattr(runtime, "SPLITS_DIR", tmp_path / "does-not-matter")
    runtime.init_dataset_mappings()
    assert runtime.gloss_to_videos is existing


# --------------------------------------------------------------------------- hardware detection


@pytest.fixture
def fresh_hardware_cache(monkeypatch):
    monkeypatch.setattr(runtime, "_hardware_checked", False)
    monkeypatch.setattr(runtime, "_cached_hardware_device", None)


def test_detects_the_apple_chip_name(monkeypatch, fresh_hardware_cache):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **k: "Apple M2 Pro\n")
    assert runtime.detect_hardware_device() == "M2 Pro"


def test_falls_back_to_the_processor_name(monkeypatch, fresh_hardware_cache):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.platform, "processor", lambda: "x86_64")
    assert runtime.detect_hardware_device() == "x86_64"


def test_hardware_lookup_failure_reports_nothing(monkeypatch, fresh_hardware_cache):
    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired("sysctl", 1.5)

    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.subprocess, "check_output", fail)
    assert runtime.detect_hardware_device() is None


def test_hardware_is_looked_up_only_once(monkeypatch, fresh_hardware_cache):
    calls = []
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.platform, "processor", lambda: calls.append(1) or "arm64")
    runtime.detect_hardware_device()
    runtime.detect_hardware_device()
    assert len(calls) == 1


# --------------------------------------------------------------------------- evaluation metrics


@pytest.fixture
def model_dirs(monkeypatch, tmp_path):
    exp13 = tmp_path / "exp13"
    prod = tmp_path / "production"
    ens = tmp_path / "ensemble_v2"
    for d in (exp13, prod, ens):
        d.mkdir()
    monkeypatch.setattr(runtime, "EXP13_CHECKPOINT", exp13 / "best_model.pth")
    monkeypatch.setattr(runtime, "PRODUCTION_CHECKPOINT", prod / "best_model.pth")
    monkeypatch.setattr(runtime, "ENSEMBLE_CONFIG_PATH", ens / "ensemble_config.json")
    return exp13, prod, ens


def test_metrics_are_empty_without_artifacts(model_dirs):
    assert runtime.load_evaluation_metrics() == {}


def test_metrics_are_read_and_rounded(model_dirs):
    exp13, prod, _ = model_dirs
    (exp13 / "eval_results.json").write_text(json.dumps({"test_top1_accuracy": 61.234, "test_top5_accuracy": 85.678}))
    (prod / "model_metadata.json").write_text(
        json.dumps({"source_experiment": "exp5", "test_metrics": {"test_top1_accuracy": 48.619}})
    )
    metrics = runtime.load_evaluation_metrics()
    assert metrics["exp13"]["top1_accuracy"] == 61.23
    assert metrics["exp13"]["top5_accuracy"] == 85.68
    assert metrics["production"] == {"experiment": "exp5", "top1_accuracy": 48.62, "top5_accuracy": None}


def test_promoted_ensemble_metrics_replace_the_production_entry(model_dirs):
    _, prod, ens = model_dirs
    (prod / "model_metadata.json").write_text(json.dumps({"test_metrics": {"test_top1_accuracy": 48.6}}))
    (ens / "ensemble_config.json").write_text(
        json.dumps(
            {
                "promoted": True,
                "version": "ensemble_v2",
                "test_summary": {"test_top1": 71.894, "test_top5": 90.381, "ood_auroc": 0.987654321},
            }
        )
    )
    production = runtime.load_evaluation_metrics()["production"]
    assert production["experiment"] == "ensemble_v2"
    assert production["top1_accuracy"] == 71.89
    assert production["top5_accuracy"] == 90.38
    assert production["ood_auroc"] == 0.98765


def test_unpromoted_ensemble_is_ignored(model_dirs):
    _, _, ens = model_dirs
    (ens / "ensemble_config.json").write_text(json.dumps({"promoted": False, "test_summary": {"test_top1": 99}}))
    assert "production" not in runtime.load_evaluation_metrics()


def test_corrupt_metric_files_are_skipped(model_dirs):
    exp13, prod, ens = model_dirs
    (exp13 / "eval_results.json").write_text("{not json")
    (prod / "model_metadata.json").write_text("[]")
    (ens / "ensemble_config.json").write_text("{")
    assert runtime.load_evaluation_metrics() == {}


# --------------------------------------------------------------------------- dictionary cache


@pytest.fixture
def empty_dictionary_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "_dictionary_cache", None)
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    return tmp_path / "data" / "dictionary_exemplars_32.npz"


def test_dictionary_cache_is_none_without_the_file(empty_dictionary_cache):
    assert runtime.get_dictionary_cache() is None


def test_dictionary_cache_indexes_glosses_and_stores_half_precision(empty_dictionary_cache):
    np.savez(
        empty_dictionary_cache,
        class_names=np.array(["hello", "yes"]),
        frames=np.zeros((2, 32, 42, 3), dtype=np.float32),
        two_hand=np.array([False, True]),
        handshapes=np.array(["5", "S"]),
        steps_json=np.array(["[]", "[]"]),
    )
    cache = runtime.get_dictionary_cache()
    assert cache["index"] == {"HELLO": 0, "YES": 1}
    assert cache["frames"].dtype == np.float16
    assert runtime.get_dictionary_cache() is cache
