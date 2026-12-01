import json
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from signbridge.inference.vocabulary import conversation_glosses, demo_glosses, restrict_prediction
from signbridge.web.app import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _result(top, no_sign=False):
    return {
        "predicted_gloss": "NO_SIGN" if no_sign else top[0][0],
        "raw_predicted_gloss": top[0][0],
        "confidence": 90.0 if no_sign else top[0][1],
        "raw_confidence": top[0][1],
        "is_no_sign": no_sign,
        "top_k": [{"gloss": g, "confidence": c} for g, c in top],
    }


class TestConversationVocabulary(unittest.TestCase):
    def test_expands_numbered_variants(self) -> None:
        allowed = conversation_glosses(("WANT1", "WANT2", "WATER", "BISON", "WATERFALL", "ME"))
        self.assertEqual(allowed, frozenset({"WANT1", "WANT2", "WATER", "ME"}))

    def test_restrict_keeps_only_allowed_and_renormalises(self) -> None:
        res = _result([("BISON", 40.0), ("WATER", 30.0), ("ZEBRA", 10.0), ("WANT1", 20.0)])
        out = restrict_prediction(res, frozenset({"WATER", "WANT1"}), top_k=5)
        self.assertEqual([c["gloss"] for c in out["top_k"]], ["WATER", "WANT1"])
        self.assertAlmostEqual(sum(c["confidence"] for c in out["top_k"]), 100.0, places=1)
        self.assertEqual(out["predicted_gloss"], "WATER")
        self.assertEqual(out["vocabulary"], "conversation")

    def test_off_vocabulary_sign_stays_low_confidence(self) -> None:
        res = _result([("BISON", 97.0), ("WATER", 2.0), ("WANT1", 1.0)])
        out = restrict_prediction(res, frozenset({"WATER", "WANT1"}), top_k=5)
        self.assertLess(out["confidence"], 18.0)  # below the continuous decoder's commit threshold

    def test_numbered_variants_are_merged(self) -> None:
        res = _result([("WATER", 40.0), ("WANT1", 30.0), ("WANT2", 25.0), ("BISON", 5.0)])
        out = restrict_prediction(res, frozenset({"WATER", "WANT1", "WANT2"}), top_k=5)
        self.assertEqual([c["gloss"] for c in out["top_k"]], ["WANT1", "WATER"])
        self.assertEqual(out["predicted_gloss"], "WANT1")
        self.assertAlmostEqual(out["top_k"][0]["confidence"], 55.0 / 0.95, places=1)

    def test_demo_vocabulary_is_a_small_conversation_subset(self) -> None:
        names = ("HELLO", "WANT1", "EAT1", "EAT2", "GOOD", "BISON", "FAMILY")
        demo = demo_glosses(names)
        self.assertEqual(demo, frozenset({"HELLO", "EAT1", "EAT2", "FAMILY"}))
        self.assertTrue(demo <= conversation_glosses(names))

    def test_label_is_reported(self) -> None:
        res = _result([("HELLO", 80.0)])
        out = restrict_prediction(res, frozenset({"HELLO"}), top_k=5, label="demo")
        self.assertEqual(out["vocabulary"], "demo")

    def test_no_sign_is_preserved(self) -> None:
        res = _result([("BISON", 50.0), ("WATER", 30.0)], no_sign=True)
        out = restrict_prediction(res, frozenset({"WATER"}), top_k=5)
        self.assertTrue(out["is_no_sign"])
        self.assertEqual(out["predicted_gloss"], "NO_SIGN")


class TestConversationModeApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        packed = PROJECT_ROOT / "landmark_cache_packed"
        cls.has_packed = (packed / "test_x.npy").exists()
        if cls.has_packed:
            cls.test_x = np.load(packed / "test_x.npy", mmap_mode="r")
            cls.test_y = np.load(packed / "test_y.npy", mmap_mode="r")
            cls.class_names = json.loads((packed / "class_names.json").read_text(encoding="utf-8"))

    def test_conversation_endpoint_lists_everyday_signs(self) -> None:
        resp = self.client.get("/api/vocabulary/conversation")
        self.assertEqual(resp.status_code, 200)
        glosses = set(resp.json()["glosses"])
        self.assertTrue({"HELLO", "WATER", "SCHOOL"} <= glosses)
        self.assertNotIn("BISON", glosses)

    def test_predict_sequence_conversation_mode_returns_only_conversation_glosses(self) -> None:
        if not self.has_packed:
            self.skipTest("packed landmark cache not available")
        allowed = set(self.client.get("/api/vocabulary/conversation").json()["glosses"])
        idx = next(i for i in range(len(self.test_y)) if self.class_names[int(self.test_y[i])] in allowed)
        seq = np.asarray(self.test_x[idx], dtype=np.float32).tolist()
        full = self.client.post("/api/predict/sequence", json={"sequence": seq, "top_k": 5}).json()
        conv = self.client.post(
            "/api/predict/sequence", json={"sequence": seq, "top_k": 5, "vocabulary": "conversation"}
        ).json()
        self.assertNotIn("vocabulary", full)
        self.assertEqual(conv["vocabulary"], "conversation")
        self.assertTrue(all(c["gloss"] in allowed for c in conv["top_k"]))
        self.assertEqual(len(conv["top_k"]), 5)


if __name__ == "__main__":
    unittest.main()
