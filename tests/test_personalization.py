"""Personalization: storing a learner's own sign samples and building per-sign prototypes.

Every test works in a temporary directory, so no real user data is touched.
"""

import json

import numpy as np
import pytest

from signbridge.personalization.manager import PersonalizationManager
from signbridge.personalization.models import (
    PersonalizationConfig,
    PersonalSignPrototype,
    PersonalSignSample,
)
from signbridge.personalization.quality import SampleQualityChecker

GOOD_QUALITY = {"valid": True, "score": 88.0, "feedback": "Good sample ✓"}
BAD_QUALITY = {"valid": False, "score": 20.0, "feedback": "No hand detected."}
EMBED_DIM = 16


def unit(seed: int) -> np.ndarray:
    """A random unit embedding; different seeds are far from duplicates of each other."""
    v = np.random.default_rng(seed).normal(size=EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def near(base: np.ndarray, seed: int, noise: float = 0.15) -> np.ndarray:
    """An embedding close to `base`, but not close enough to count as a duplicate."""
    v = base + noise * np.random.default_rng(seed).normal(size=EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def moving_sequence(frames: int = 32) -> np.ndarray:
    """A (frames, 42, 3) clip with one clearly visible, moving hand."""
    seq = np.zeros((frames, 42, 3), dtype=np.float32)
    for t in range(frames):
        seq[t, :21, 0] = 0.3 + 0.01 * t
        seq[t, :21, 1] = 0.5 + 0.02 * np.sin(t / 3)
    return seq


@pytest.fixture
def manager(tmp_path):
    return PersonalizationManager(data_dir=tmp_path / "personalization")


@pytest.fixture
def sequence():
    return moving_sequence()


# --------------------------------------------------------------------------- models


def test_sample_gets_an_id_from_its_gloss():
    s = PersonalSignSample("HELLO", np.zeros((2, 2)), unit(0), 90.0, "ok", True, "2026-01-01")
    assert s.sample_id.startswith("HELLO_")


def test_sample_round_trips_through_a_dict():
    original = PersonalSignSample("HELLO", np.ones((2, 3)), unit(1), 77.5, "fine", False, "2026-01-01", "id-1")
    restored = PersonalSignSample.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored.sample_id == "id-1"
    assert restored.is_active is False
    np.testing.assert_allclose(restored.embedding, original.embedding, rtol=1e-6)
    np.testing.assert_array_equal(restored.sequence, original.sequence)


def test_prototype_round_trips_through_a_dict():
    original = PersonalSignPrototype("YES", unit(2), 4, 0.91, "2026-01-01")
    restored = PersonalSignPrototype.from_dict(original.to_dict())
    assert (restored.gloss, restored.sample_count, restored.average_similarity_to_others) == ("YES", 4, 0.91)
    np.testing.assert_allclose(restored.embedding, original.embedding, rtol=1e-6)


# --------------------------------------------------------------------------- manager: setup and empty state


def test_creates_the_default_user_folders(tmp_path):
    PersonalizationManager(data_dir=tmp_path / "p")
    assert (tmp_path / "p" / "default" / "signs").is_dir()
    assert (tmp_path / "p" / "default" / "prototypes").is_dir()


def test_new_profile_and_model_state_have_safe_defaults(manager):
    profile = manager.get_profile()
    assert profile["user_id"] == "default"
    assert profile["personalized_signs"] == []
    assert profile["total_samples"] == 0

    state = manager.get_model_state()
    assert state["enabled"] is False
    assert state["total_signs_personalized"] == 0
    assert set(state["thresholds"]) == {
        "rerank_similarity_threshold",
        "rerank_margin_threshold",
        "override_similarity_threshold",
    }


def test_unknown_user_and_sign_are_empty(manager):
    assert manager.list_personalized_signs("nobody") == []
    assert manager.get_all_sample_banks("nobody") == {}
    assert manager.get_personalized_sign_detail("HELLO") == {
        "gloss": "HELLO",
        "samples": [],
        "prototype": None,
        "exists": False,
    }


# --------------------------------------------------------------------------- manager: saving samples


def test_save_sample_stores_a_normalized_embedding(manager, sequence):
    result = manager.save_sample("HELLO", sequence, unit(3) * 5.0, GOOD_QUALITY)
    assert result["is_active"] is True
    assert result["total_samples"] == 1

    banks = manager.get_all_sample_banks()
    assert list(banks) == ["HELLO"]
    assert banks["HELLO"].shape == (1, EMBED_DIM)
    assert np.linalg.norm(banks["HELLO"][0]) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "embedding",
    [np.zeros(EMBED_DIM), np.full(EMBED_DIM, np.nan), np.ones((2, EMBED_DIM))],
    ids=["zero", "nan", "2d"],
)
def test_save_sample_rejects_unusable_embeddings(manager, sequence, embedding):
    with pytest.raises(ValueError):
        manager.save_sample("HELLO", sequence, embedding, GOOD_QUALITY)


def test_repeated_window_of_the_same_gesture_is_not_stored_twice(manager, sequence):
    first = manager.save_sample("HELLO", sequence, unit(4), GOOD_QUALITY)
    again = manager.save_sample("HELLO", sequence, unit(4), GOOD_QUALITY)
    assert again["duplicate"] is True
    assert again["sample_id"] == first["sample_id"]
    assert again["total_samples"] == 1


def test_low_quality_samples_are_kept_but_inactive(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(5), BAD_QUALITY)
    [sign] = manager.list_personalized_signs()
    assert sign["total_samples"] == 1
    assert sign["active_samples"] == 0
    assert manager.get_all_sample_banks() == {}


def test_detail_lists_samples_without_raw_data(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(6), GOOD_QUALITY)
    detail = manager.get_personalized_sign_detail("HELLO")
    assert detail["exists"] is True
    assert detail["sample_count"] == 1
    assert detail["active_sample_count"] == 1
    assert "sequence" not in detail["samples"][0]
    assert "embedding" not in detail["samples"][0]


def test_profile_tracks_signs_and_sample_totals(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(7), GOOD_QUALITY)
    manager.save_sample("HELLO", sequence, unit(8), GOOD_QUALITY)
    manager.save_sample("YES", sequence, unit(9), GOOD_QUALITY)
    profile = manager.get_profile()
    assert sorted(profile["personalized_signs"]) == ["HELLO", "YES"]
    assert profile["total_samples"] == 3


def test_samples_are_kept_per_user(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(10), GOOD_QUALITY, user_id="alice")
    assert [s["gloss"] for s in manager.list_personalized_signs("alice")] == ["HELLO"]
    assert manager.list_personalized_signs("default") == []


# --------------------------------------------------------------------------- manager: prototypes


def test_prototype_appears_once_enough_samples_are_recorded(manager, sequence):
    base = unit(11)
    for i in range(2):
        manager.save_sample("HELLO", sequence, near(base, 100 + i), GOOD_QUALITY)
    assert manager.get_all_prototypes() == {}

    manager.save_sample("HELLO", sequence, near(base, 102), GOOD_QUALITY)
    prototypes = manager.get_all_prototypes()
    assert list(prototypes) == ["HELLO"]
    assert np.linalg.norm(prototypes["HELLO"]) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(prototypes["HELLO"], base)) > 0.9

    [sign] = manager.list_personalized_signs()
    assert sign["has_prototype"] is True
    assert sign["prototype_sample_count"] == 3


def test_retrain_prototype_reports_status(manager, sequence):
    assert manager.retrain_prototype("HELLO") == {"gloss": "HELLO", "status": "no_active_samples"}

    base = unit(12)
    for i in range(3):
        manager.save_sample("HELLO", sequence, near(base, 200 + i), GOOD_QUALITY)
    result = manager.retrain_prototype("HELLO")
    assert result["status"] == "recomputed"
    assert result["sample_count"] == 3
    assert 0.0 < result["average_similarity_to_others"] <= 1.0


def test_train_custom_model_builds_prototypes_even_from_one_sample(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(13), GOOD_QUALITY)
    base = unit(14)
    for i in range(3):
        manager.save_sample("YES", sequence, near(base, 300 + i), GOOD_QUALITY)

    result = manager.train_custom_model()
    trained = {item["gloss"]: item for item in result["trained_signs"]}
    assert result["enabled"] is True
    assert result["total_signs"] == 2
    assert result["total_samples"] == 4
    assert trained["HELLO"]["ready"] is False  # below the 3-sample minimum
    assert trained["YES"]["ready"] is True

    state = manager.get_model_state()
    assert state["enabled"] is True
    assert state["total_signs_personalized"] == 2


def test_train_custom_model_with_no_signs_stays_disabled(manager):
    result = manager.train_custom_model()
    assert result["enabled"] is False
    assert result["trained_signs"] == []


# --------------------------------------------------------------------------- manager: deleting


def test_delete_sample_removes_its_files(manager, sequence):
    keep = manager.save_sample("HELLO", sequence, unit(15), GOOD_QUALITY)
    drop = manager.save_sample("HELLO", sequence, unit(16), GOOD_QUALITY)
    assert manager.delete_sample("HELLO", drop["sample_id"]) == {
        "gloss": "HELLO",
        "sample_id": drop["sample_id"],
        "deleted": True,
    }
    samples = manager.get_personalized_sign_detail("HELLO")["samples"]
    assert [s["sample_id"] for s in samples] == [keep["sample_id"]]
    assert manager.get_profile()["total_samples"] == 1


def test_delete_missing_sample_is_harmless(manager):
    assert manager.delete_sample("HELLO", "missing")["deleted"] is True


def test_forget_sign_removes_it_everywhere(manager, sequence):
    base = unit(17)
    for i in range(3):
        manager.save_sample("HELLO", sequence, near(base, 400 + i), GOOD_QUALITY)
    manager.save_sample("YES", sequence, unit(18), GOOD_QUALITY)

    manager.forget_sign("HELLO")
    assert [s["gloss"] for s in manager.list_personalized_signs()] == ["YES"]
    assert "HELLO" not in manager.get_all_prototypes()
    profile = manager.get_profile()
    assert profile["personalized_signs"] == ["YES"]
    assert profile["total_samples"] == 1


@pytest.mark.parametrize("remove_user_dir", [False, True])
def test_delete_all_personalization(manager, sequence, tmp_path, remove_user_dir):
    manager.save_sample("HELLO", sequence, unit(19), GOOD_QUALITY)
    result = manager.delete_all_personalization(remove_user_dir=remove_user_dir)
    assert result["deleted"] is True
    assert manager.list_personalized_signs() == []
    user_dir = tmp_path / "personalization" / "default"
    assert user_dir.exists() is (not remove_user_dir)


# --------------------------------------------------------------------------- manager: config and embeddings


def test_set_config_persists_thresholds(manager):
    manager.set_config(PersonalizationConfig(enabled=True, rerank_similarity_threshold=0.6))
    assert manager.get_config()["rerank_similarity_threshold"] == 0.6
    assert manager.get_model_state()["enabled"] is True


def test_set_config_keeps_an_existing_enabled_flag(manager, sequence):
    manager.save_sample("HELLO", sequence, unit(20), GOOD_QUALITY)
    manager.train_custom_model()  # saves state with enabled=True
    manager.set_config(PersonalizationConfig(enabled=False))
    assert manager.get_model_state()["enabled"] is True


def test_extract_embedding_needs_a_predictor(manager, sequence):
    with pytest.raises(RuntimeError):
        manager.extract_embedding(sequence)


def test_extract_embedding_uses_the_predictor(tmp_path, sequence):
    class FakePredictor:
        def extract_embedding(self, seq, is_normalized):
            assert is_normalized is False
            return np.full(EMBED_DIM, float(seq.shape[0]), dtype=np.float32)

    m = PersonalizationManager(data_dir=tmp_path, predictor=FakePredictor())
    np.testing.assert_array_equal(m.extract_embedding(sequence), np.full(EMBED_DIM, 32.0))


def test_check_sample_quality_delegates_to_the_checker(manager, sequence):
    assert manager.check_sample_quality(sequence) == SampleQualityChecker.check(sequence)


# --------------------------------------------------------------------------- sample quality checker


def test_quality_accepts_a_clear_moving_sign(sequence):
    result = SampleQualityChecker.check(sequence)
    assert result["valid"] is True
    assert 0 < result["score"] <= 100
    assert result["active_frames"] == 32


def test_quality_accepts_flattened_input(sequence):
    assert SampleQualityChecker.check(sequence.reshape(-1))["valid"] is True
    assert SampleQualityChecker.check(sequence.reshape(32, -1))["valid"] is True


@pytest.mark.parametrize(
    ("make", "feedback"),
    [
        (lambda s: None, "No sequence data received."),
        (lambda s: np.array([]), "Empty sequence."),
        (lambda s: np.where(np.arange(s.size).reshape(s.shape) == 0, np.nan, s), "NaN"),
        (lambda s: np.where(np.arange(s.size).reshape(s.shape) == 0, np.inf, s), "Inf"),
        (lambda s: s[:20], "Expected 32 frames"),
        (lambda s: np.zeros((32, 10, 3)), "Unexpected shape"),
        (lambda s: np.zeros_like(s), "Too many empty frames"),
    ],
    ids=["none", "empty", "nan", "inf", "short", "bad-shape", "all-empty"],
)
def test_quality_rejects_unusable_clips(sequence, make, feedback):
    result = SampleQualityChecker.check(make(sequence))
    assert result["valid"] is False
    assert feedback in result["feedback"]


def test_quality_rejects_a_hand_that_never_moves():
    still = np.zeros((32, 42, 3), dtype=np.float32)
    still[:, :21, :2] = 0.5
    result = SampleQualityChecker.check(still)
    assert result["valid"] is False
    assert "movement" in result["feedback"]


def test_quality_rejects_too_few_active_frames(sequence):
    sparse = np.zeros_like(sequence)
    sparse[:7] = sequence[:7]
    result = SampleQualityChecker.check(sparse)
    assert result["valid"] is False
