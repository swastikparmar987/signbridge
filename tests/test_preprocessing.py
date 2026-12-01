"""Unit tests for landmark preprocessing and the 476-D kinematic feature builder.

Pure NumPy: no model weights or PyTorch needed, so these run in CI and fresh clones.
"""

import numpy as np
import pytest

from signbridge.continuous.segmenter import resample_sequence_aware
from signbridge.preprocessing.features import build_palm_normals, build_xyz_velocity_features
from signbridge.preprocessing.kinematics import build_kinematic_v2_numpy
from signbridge.preprocessing.landmarks import (
    compute_sequence_activity,
    get_sampled_frame_indices,
    mirror_sequence_x,
)
from signbridge.preprocessing.normalize import normalize_hand, normalize_sequence

RNG = np.random.default_rng(7)


def make_hand(offset=(0.5, 0.5, 0.0), scale=0.1) -> np.ndarray:
    """A plausible 21-point hand: wrist at `offset`, fingers spread upward."""
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[0] = offset
    for finger in range(5):
        for joint in range(4):
            idx = 1 + finger * 4 + joint
            hand[idx] = (
                offset[0] + (finger - 2) * 0.3 * scale,
                offset[1] - (joint + 1) * 0.35 * scale,
                offset[2] + 0.01 * joint,
            )
    return hand


def make_sequence(frames=32, moving=False, two_hands=False) -> np.ndarray:
    seq = np.zeros((frames, 42, 3), dtype=np.float32)
    for t in range(frames):
        dx = 0.01 * t if moving else 0.0
        seq[t, :21] = make_hand(offset=(0.4 + dx, 0.6, 0.0))
        if two_hands:
            seq[t, 21:] = make_hand(offset=(0.7 - dx, 0.6, 0.0))
    return seq


# ---------------------------------------------------------------- normalize_hand


class TestNormalizeHand:
    def test_missing_hand_stays_zero(self):
        out = normalize_hand(np.zeros((21, 3)))
        assert out.shape == (21, 3)
        assert np.all(out == 0)

    def test_wrist_moves_to_origin(self):
        out = normalize_hand(make_hand())
        assert np.allclose(out[0], 0.0)

    def test_wrist_to_middle_mcp_has_unit_length(self):
        out = normalize_hand(make_hand())
        assert np.linalg.norm(out[9] - out[0]) == pytest.approx(1.0, abs=1e-5)

    def test_invariant_to_translation_and_scale(self):
        a = normalize_hand(make_hand(offset=(0.2, 0.3, 0.0), scale=0.1))
        b = normalize_hand(make_hand(offset=(0.6, 0.7, 0.0), scale=0.1) * 1.0)
        assert np.allclose(a, b, atol=1e-5)
        c = normalize_hand(make_hand(offset=(0.2, 0.3, 0.0)) * 3.0)
        assert np.allclose(a, c, atol=1e-5)

    def test_nan_and_inf_are_sanitised(self):
        hand = make_hand()
        hand[5, 0] = np.nan
        hand[6, 1] = np.inf
        out = normalize_hand(hand)
        assert np.all(np.isfinite(out))

    def test_returns_float32(self):
        assert normalize_hand(make_hand().astype(np.float64)).dtype == np.float32


class TestNormalizeSequence:
    def test_accepts_flat_126_layout(self):
        seq = make_sequence(two_hands=True)
        flat = seq.reshape(32, 126)
        assert np.allclose(normalize_sequence(flat), normalize_sequence(seq))

    def test_output_shape(self):
        assert normalize_sequence(make_sequence()).shape == (32, 42, 3)

    def test_rejects_invalid_shape(self):
        with pytest.raises(ValueError):
            normalize_sequence(np.zeros((32, 40, 3)))

    def test_each_hand_normalised_independently(self):
        seq = make_sequence(two_hands=True)
        out = normalize_sequence(seq)
        assert np.allclose(out[:, 0], 0.0)
        assert np.allclose(out[:, 21], 0.0)


# ---------------------------------------------------------------- landmarks helpers


class TestSampledFrameIndices:
    def test_no_frames_returns_none(self):
        assert get_sampled_frame_indices(0) is None

    def test_single_frame_repeats(self):
        idx = get_sampled_frame_indices(1)
        assert len(idx) == 32 and np.all(idx == 0)

    def test_covers_first_and_last_frame_in_order(self):
        idx = get_sampled_frame_indices(100)
        assert len(idx) == 32
        assert idx[0] == 0 and idx[-1] == 99
        assert np.all(np.diff(idx) >= 0)


class TestMirrorSequence:
    def test_mirrors_x_of_active_points_only(self):
        seq = make_sequence()
        out = mirror_sequence_x(seq)
        assert np.allclose(out[:, :21, 0], 1.0 - seq[:, :21, 0])
        assert np.all(out[:, 21:] == 0), "missing second hand must stay exactly zero"

    def test_swap_slots_moves_hands(self):
        seq = make_sequence()
        out = mirror_sequence_x(seq, swap_slots=True)
        assert np.all(out[:, :21] == 0)
        assert np.any(out[:, 21:] != 0)

    def test_mirroring_twice_is_identity(self):
        seq = make_sequence(two_hands=True)
        assert np.allclose(mirror_sequence_x(mirror_sequence_x(seq)), seq, atol=1e-6)


class TestSequenceActivity:
    def test_empty_sequence(self):
        stats = compute_sequence_activity(np.zeros((0, 42, 3)))
        assert stats["active_frames"] == 0 and stats["motion_score"] == 0.0

    def test_no_hands_is_inactive(self):
        stats = compute_sequence_activity(np.zeros((32, 42, 3)))
        assert stats["active_frame_ratio"] == 0.0

    def test_moving_hand_scores_higher_than_resting_hand(self):
        still = compute_sequence_activity(make_sequence(moving=False))
        moving = compute_sequence_activity(make_sequence(moving=True))
        assert still["active_frame_ratio"] == 1.0
        assert still["motion_score"] == pytest.approx(0.0, abs=1e-6)
        assert moving["motion_score"] > still["motion_score"]
        assert moving["mean_wrist_speed"] > 0


# ---------------------------------------------------------------- features


class TestKinematicFeatures:
    def test_output_has_476_features_per_frame(self):
        out = build_kinematic_v2_numpy(make_sequence(two_hands=True))
        assert out.shape == (1, 32, 476)
        assert out.dtype == np.float32

    def test_accepts_flat_and_batched_layouts(self):
        seq = make_sequence(moving=True, two_hands=True)
        a = build_kinematic_v2_numpy(seq)
        b = build_kinematic_v2_numpy(seq.reshape(32, 126))
        c = build_kinematic_v2_numpy(np.stack([seq, seq]))
        assert np.allclose(a, b)
        assert c.shape == (2, 32, 476)
        assert np.allclose(c[0], a[0], atol=1e-5)

    def test_all_values_finite_even_without_hands(self):
        assert np.all(np.isfinite(build_kinematic_v2_numpy(np.zeros((32, 42, 3)))))

    def test_noisy_input_stays_finite(self):
        noisy = make_sequence(two_hands=True) + RNG.normal(0, 0.01, (32, 42, 3)).astype(np.float32)
        noisy[3, 5, 0] = np.nan
        assert np.all(np.isfinite(build_kinematic_v2_numpy(noisy)))

    def test_rejects_invalid_shape(self):
        with pytest.raises(ValueError):
            build_kinematic_v2_numpy(np.zeros((32, 10, 3)))

    def test_motion_changes_features(self):
        still = build_kinematic_v2_numpy(make_sequence())
        moving = build_kinematic_v2_numpy(make_sequence(moving=True))
        assert not np.allclose(still, moving)


class TestAuxiliaryFeatures:
    def test_velocity_features_shape(self):
        out = build_xyz_velocity_features(normalize_sequence(make_sequence(moving=True)))
        assert out.shape[0] == 32
        assert np.all(np.isfinite(out))

    def test_static_sequence_has_zero_velocity_part(self):
        seq = normalize_sequence(make_sequence())
        out = build_xyz_velocity_features(seq)
        assert np.allclose(out[:, out.shape[1] // 2 :], 0.0, atol=1e-6)

    def test_palm_normals_are_unit_or_zero(self):
        normals = build_palm_normals(make_sequence(two_hands=True))
        norms = np.linalg.norm(normals.reshape(32, -1, 3), axis=-1)
        assert np.all((np.abs(norms - 1.0) < 1e-3) | (norms < 1e-6))


# ---------------------------------------------------------------- resampling


class TestResampleSequenceAware:
    @pytest.mark.parametrize("length", [1, 10, 32, 75])
    def test_always_returns_target_length(self, length):
        out = resample_sequence_aware(make_sequence(frames=length), target_len=32)
        assert out.shape == (32, 42, 3)

    def test_empty_input_gives_zeros(self):
        out = resample_sequence_aware(np.zeros((0, 42, 3)))
        assert out.shape == (32, 42, 3) and np.all(out == 0)

    def test_missing_hand_is_not_dragged_through_origin(self):
        seq = make_sequence(frames=20)
        seq[10:, :21] = 0.0  # hand disappears halfway
        out = resample_sequence_aware(seq, target_len=32)
        active = np.abs(out[:, :21]).sum(axis=(1, 2)) > 1e-4
        # Active frames must hold real wrist positions, never a blend toward (0, 0, 0)
        assert np.all(out[active, 0, 0] > 0.3)
