import { describe, test } from "node:test"
import assert from "node:assert/strict"

import {
  cleanConfidencePercentage,
  formatGlossLabel,
  inferenceIntervalMs,
  isNoSignPrediction,
  normalizeContinuousConfPct,
  toGlossCandidates,
  toLetterCandidates,
  vocabularyFor
} from "../lib/recognition/format.ts"

describe("cleanConfidencePercentage", () => {
  test("rounds to one decimal", () => {
    assert.equal(cleanConfidencePercentage(87.456), 87.5)
  })

  test("clamps into [0.1, 99.9] so the UI never shows 0% or 100% for a real prediction", () => {
    assert.equal(cleanConfidencePercentage(100), 99.9)
    assert.equal(cleanConfidencePercentage(250), 99.9)
    assert.equal(cleanConfidencePercentage(0.01), 0.1)
  })

  test("parses numeric strings", () => {
    assert.equal(cleanConfidencePercentage("42.04"), 42)
  })

  test("returns 0 for missing, non-positive or non-numeric input", () => {
    for (const raw of [undefined, null, 0, -5, "abc", NaN, Infinity, {}]) {
      assert.equal(cleanConfidencePercentage(raw), 0, `input ${String(raw)}`)
    }
  })
})

describe("normalizeContinuousConfPct", () => {
  test("treats values up to 1 as probabilities", () => {
    assert.equal(normalizeContinuousConfPct(0.873), 87.3)
    assert.equal(normalizeContinuousConfPct(1), 99.9)
  })

  test("keeps values above 1 as percentages", () => {
    assert.equal(normalizeContinuousConfPct(64.2), 64.2)
  })

  test("returns 0 for missing or invalid input", () => {
    assert.equal(normalizeContinuousConfPct(undefined), 0)
    assert.equal(normalizeContinuousConfPct(-0.4), 0)
  })
})

describe("vocabularyFor", () => {
  test("demo mode wins over everything", () => {
    assert.equal(vocabularyFor({ demoMode: true, conversationMode: false }), "demo")
  })

  test("conversation vocabulary is the default", () => {
    assert.equal(vocabularyFor({}), "conversation")
    assert.equal(vocabularyFor({ conversationMode: true }), "conversation")
  })

  test("full vocabulary only when conversation mode is switched off", () => {
    assert.equal(vocabularyFor({ conversationMode: false }), "full")
  })
})

describe("formatGlossLabel", () => {
  test("drops the dataset's numeric variant suffix", () => {
    assert.equal(formatGlossLabel("HELLO2"), "Hello")
    assert.equal(formatGlossLabel("BANANA14"), "Banana")
  })

  test("title-cases words split on spaces and underscores", () => {
    assert.equal(formatGlossLabel("THANK_YOU"), "Thank You")
    assert.equal(formatGlossLabel("  good   MORNING "), "Good Morning")
  })

  test("keeps digits that are not a trailing suffix", () => {
    assert.equal(formatGlossLabel("9OCLOCK"), "9oclock")
  })

  test("returns an empty string for blank input", () => {
    assert.equal(formatGlossLabel("   "), "")
    assert.equal(formatGlossLabel("42"), "")
  })
})

describe("toGlossCandidates", () => {
  test("formats glosses, keeps the raw gloss and normalizes confidence", () => {
    const out = toGlossCandidates([{ gloss: "HELLO1", confidence: 0.91 }], normalizeContinuousConfPct)
    assert.deepEqual(out, [{ gloss: "Hello", rawGloss: "HELLO1", confidence: 91 }])
  })

  test("returns at most three candidates", () => {
    const raw = ["A", "B", "C", "D", "E"].map((g) => ({ gloss: `WORD${g}`, confidence: 50 }))
    assert.equal(toGlossCandidates(raw, cleanConfidencePercentage).length, 3)
  })

  test("drops entries whose gloss is blank after formatting", () => {
    const raw = [{ gloss: "" }, { gloss: "7" }, null]
    assert.deepEqual(toGlossCandidates(raw, cleanConfidencePercentage), [])
    const kept = toGlossCandidates([{ gloss: "" }, { gloss: "YES", confidence: 70 }], cleanConfidencePercentage)
    assert.deepEqual(kept, [{ gloss: "Yes", rawGloss: "YES", confidence: 70 }])
  })

  test("returns an empty list when the backend sends no array", () => {
    assert.deepEqual(toGlossCandidates(undefined, cleanConfidencePercentage), [])
    assert.deepEqual(toGlossCandidates({ gloss: "HELLO" }, cleanConfidencePercentage), [])
  })
})

describe("toLetterCandidates", () => {
  test("keeps letters as sent", () => {
    const out = toLetterCandidates([
      { char: "A", confidence: 80.04 },
      { char: "S", confidence: 10 }
    ])
    assert.deepEqual(out, [
      { gloss: "A", rawGloss: "A", confidence: 80 },
      { gloss: "S", rawGloss: "S", confidence: 10 }
    ])
  })

  test("caps the list at three and tolerates missing fields", () => {
    const out = toLetterCandidates([{ char: "A" }, {}, { char: "C" }, { char: "D" }])
    assert.equal(out.length, 3)
    assert.deepEqual(out[1], { gloss: "", rawGloss: "", confidence: 0 })
  })

  test("returns an empty list for non-array input", () => {
    assert.deepEqual(toLetterCandidates(null), [])
  })
})

describe("isNoSignPrediction", () => {
  test("recognizes every no-sign token, case-insensitively", () => {
    for (const gloss of ["NO_SIGN", "_no_sign", "<blank>", " NO_SIGN "]) {
      assert.equal(isNoSignPrediction(gloss), true, gloss)
    }
  })

  test("honours the backend's explicit flag", () => {
    assert.equal(isNoSignPrediction("HELLO", true), true)
  })

  test("is false for real glosses", () => {
    assert.equal(isNoSignPrediction("HELLO"), false)
    assert.equal(isNoSignPrediction("SIGN"), false)
  })
})

describe("inferenceIntervalMs", () => {
  test("polls continuous signing fastest and isolated words slowest", () => {
    assert.ok(inferenceIntervalMs("Continuous") < inferenceIntervalMs("Fingerspelling"))
    assert.ok(inferenceIntervalMs("Fingerspelling") < inferenceIntervalMs("Word"))
  })
})
