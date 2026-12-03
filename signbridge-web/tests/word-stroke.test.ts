import { describe, test } from "node:test"
import assert from "node:assert/strict"

import {
  createWordStrokeState,
  isStrokeComplete,
  shouldStartStroke,
  STROKE_START_DISPLACEMENT,
  strokeFramesToPredict,
  type WordStrokeState
} from "../lib/recognition/word-stroke.ts"

const frame = (t: number, hasHand = true) => ({ t, landmarks: [[0, 0, 0]], hasHand })

/** A stroke that started at 0 ms with one hand frame every 30 ms up to `untilMs`. */
function strokeUntil(untilMs: number, overrides: Partial<WordStrokeState> = {}): WordStrokeState {
  const frames = []
  for (let t = 0; t <= untilMs; t += 30) frames.push(frame(t))
  return {
    ...createWordStrokeState(),
    inStroke: true,
    frames,
    startMs: 0,
    lastMotionMs: untilMs,
    lastHandMs: untilMs,
    ...overrides
  }
}

describe("createWordStrokeState", () => {
  test("starts idle with an optional cooldown", () => {
    assert.deepEqual(createWordStrokeState(), {
      inStroke: false,
      frames: [],
      startMs: 0,
      lastMotionMs: 0,
      lastHandMs: 0,
      cooldownUntilMs: 0
    })
    assert.equal(createWordStrokeState(900).cooldownUntilMs, 900)
  })
})

describe("shouldStartStroke", () => {
  const idle = createWordStrokeState()

  test("starts on a visible, moving hand", () => {
    assert.equal(shouldStartStroke(idle, true, STROKE_START_DISPLACEMENT, 0, false), true)
  })

  test("ignores a still hand", () => {
    assert.equal(shouldStartStroke(idle, true, STROKE_START_DISPLACEMENT / 2, 0, false), false)
  })

  test("ignores motion without a hand", () => {
    assert.equal(shouldStartStroke(idle, false, 0.5, 0, false), false)
  })

  test("waits for the cooldown after the previous sign", () => {
    const cooling = createWordStrokeState(1000)
    assert.equal(shouldStartStroke(cooling, true, 0.1, 999, false), false)
    assert.equal(shouldStartStroke(cooling, true, 0.1, 1000, false), true)
  })

  test("does not start while a prediction is in flight or a stroke is open", () => {
    assert.equal(shouldStartStroke(idle, true, 0.1, 0, true), false)
    assert.equal(shouldStartStroke({ ...idle, inStroke: true }, true, 0.1, 0, false), false)
  })
})

describe("isStrokeComplete", () => {
  test("stays open while the hand keeps moving", () => {
    assert.equal(isStrokeComplete(strokeUntil(300), true, 300), false)
  })

  test("ends when the hand leaves the frame after enough frames", () => {
    assert.equal(isStrokeComplete(strokeUntil(300), false, 300 + 380), true)
  })

  test("waits a moment before treating a dropped hand as the end", () => {
    assert.equal(isStrokeComplete(strokeUntil(300), false, 300 + 379), false)
  })

  test("ends when the hand holds still after a long enough sign", () => {
    const s = strokeUntil(600, { lastMotionMs: 200 })
    assert.equal(isStrokeComplete(s, true, 200 + 460), true)
  })

  test("does not end on a hold during the first half second", () => {
    const s = strokeUntil(400, { lastMotionMs: 0 })
    assert.equal(isStrokeComplete(s, true, 500), false)
  })

  test("ends signs that run too long", () => {
    assert.equal(isStrokeComplete(strokeUntil(1800), true, 1800), true)
  })

  test("needs a few hand frames before a dropped hand can end it", () => {
    const s = { ...strokeUntil(90), frames: [frame(0), frame(30), frame(60, false)] }
    assert.equal(isStrokeComplete(s, false, 1000), false)
  })
})

describe("strokeFramesToPredict", () => {
  test("drops the idle tail after the last motion", () => {
    const s = strokeUntil(600, { lastMotionMs: 300, lastHandMs: 300 })
    const out = strokeFramesToPredict(s)
    assert.ok(out.every((f) => f.t <= 420))
    assert.equal(out[out.length - 1].t, 420)
  })

  test("falls back to every frame when trimming would leave too few", () => {
    // Only frames at 0 and 100 ms fall inside the 120 ms cutoff, fewer than the 5 a prediction needs
    const frames = [0, 100, 200, 300, 400, 500].map((t) => frame(t))
    const s = { ...strokeUntil(0), frames, lastMotionMs: 0, lastHandMs: 0 }
    assert.equal(strokeFramesToPredict(s).length, frames.length)
  })
})
