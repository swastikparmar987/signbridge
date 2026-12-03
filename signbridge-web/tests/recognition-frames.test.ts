import { describe, test } from "node:test"
import assert from "node:assert/strict"

import {
  EMPTY_WRIST_SLOTS,
  FRAME_LANDMARKS,
  emptyFrame,
  frameDisplacement,
  packHandsIntoFrame,
  palmCenter,
  trimActiveWordFrames,
  type LandmarkPoint
} from "../lib/recognition/frames.ts"

/** A 21-landmark hand with every point at (x, y, z). */
function hand(x: number, y: number, z = 0): LandmarkPoint[] {
  return Array.from({ length: 21 }, () => ({ x, y, z }))
}

describe("palmCenter", () => {
  test("averages the wrist and four knuckles", () => {
    const h = hand(0, 0)
    ;[0, 5, 9, 13, 17].forEach((i, n) => {
      h[i] = { x: n * 0.1, y: 0.5 }
    })
    const c = palmCenter(h)
    assert.ok(c)
    assert.ok(Math.abs(c.x - 0.2) < 1e-9)
    assert.equal(c.y, 0.5)
  })

  test("returns null for missing or partial hands", () => {
    assert.equal(palmCenter(undefined), null)
    assert.equal(palmCenter(hand(0.5, 0.5).slice(0, 10)), null)
  })
})

describe("packHandsIntoFrame", () => {
  test("returns an all-zero 42x3 frame and unchanged slots when no hand is visible", () => {
    const prev = { slot0: [0.3, 0.3] as [number, number], slot1: null, lastSeenMs: 5 }
    const { frame, slots } = packHandsIntoFrame([], prev, 100)
    assert.equal(frame.length, FRAME_LANDMARKS)
    assert.ok(frame.every((p) => p.length === 3 && p.every((v) => v === 0)))
    assert.equal(slots, prev)
  })

  test("orders two hands left to right by wrist x", () => {
    const right = hand(0.8, 0.5, 0.1)
    const left = hand(0.2, 0.5, 0.2)
    const { frame, slots } = packHandsIntoFrame([right, left], EMPTY_WRIST_SLOTS, 100)
    assert.deepEqual(frame[0], [0.2, 0.5, 0.2])
    assert.deepEqual(frame[21], [0.8, 0.5, 0.1])
    assert.deepEqual(slots, { slot0: [0.2, 0.5], slot1: [0.8, 0.5], lastSeenMs: 100 })
  })

  test("puts a lone hand in slot 0 by default", () => {
    const { frame, slots } = packHandsIntoFrame([hand(0.5, 0.5)], EMPTY_WRIST_SLOTS, 100)
    assert.deepEqual(frame[0], [0.5, 0.5, 0])
    assert.deepEqual(frame[21], [0, 0, 0])
    assert.deepEqual(slots, { slot0: [0.5, 0.5], slot1: null, lastSeenMs: 100 })
  })

  test("keeps a lone hand in slot 1 when it is clearly the right-hand one from a moment ago", () => {
    const prev = { slot0: [0.2, 0.5] as [number, number], slot1: [0.8, 0.5] as [number, number], lastSeenMs: 100 }
    const { frame, slots } = packHandsIntoFrame([hand(0.78, 0.5)], prev, 300)
    assert.deepEqual(frame[0], [0, 0, 0])
    assert.deepEqual(frame[21], [0.78, 0.5, 0])
    assert.deepEqual(slots, { slot0: [0.2, 0.5], slot1: [0.78, 0.5], lastSeenMs: 300 })
  })

  test("forgets the two-hand layout after the slot memory expires", () => {
    const prev = { slot0: [0.2, 0.5] as [number, number], slot1: [0.8, 0.5] as [number, number], lastSeenMs: 100 }
    const { frame } = packHandsIntoFrame([hand(0.78, 0.5)], prev, 100 + 480)
    assert.deepEqual(frame[0], [0.78, 0.5, 0])
  })

  test("ignores landmarks beyond the 21st and fills a missing z with 0", () => {
    const h: LandmarkPoint[] = [...hand(0.4, 0.4), { x: 9, y: 9, z: 9 }]
    delete h[3].z
    const { frame } = packHandsIntoFrame([h], EMPTY_WRIST_SLOTS, 0)
    assert.deepEqual(frame[3], [0.4, 0.4, 0])
    assert.deepEqual(frame[21], [0, 0, 0])
  })
})

describe("frameDisplacement", () => {
  test("is 0 when no hand is visible", () => {
    const { disp, points } = frameDisplacement(emptyFrame(), { slot0: null, slot1: null })
    assert.equal(disp, 0)
    assert.deepEqual(points, { slot0: null, slot1: null })
  })

  test("credits a newly appeared hand with a small movement so it can start a stroke", () => {
    const { frame } = packHandsIntoFrame([hand(0.5, 0.5)], EMPTY_WRIST_SLOTS, 0)
    const { disp, points } = frameDisplacement(frame, { slot0: null, slot1: null })
    assert.equal(disp, 0.025)
    assert.deepEqual(points.slot0, [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
  })

  test("measures the largest wrist or fingertip shift since the previous frame", () => {
    const { frame } = packHandsIntoFrame([hand(0.5, 0.5)], EMPTY_WRIST_SLOTS, 0)
    const prev = { slot0: [0.5, 0.5, 0.47, 0.46, 0.5, 0.5], slot1: null }
    const { disp } = frameDisplacement(frame, prev)
    assert.ok(Math.abs(disp - 0.05) < 1e-9)
  })

  test("is 0 for a perfectly still hand", () => {
    const { frame } = packHandsIntoFrame([hand(0.5, 0.5)], EMPTY_WRIST_SLOTS, 0)
    const first = frameDisplacement(frame, { slot0: null, slot1: null })
    assert.equal(frameDisplacement(frame, first.points).disp, 0)
  })
})

describe("trimActiveWordFrames", () => {
  const f = (id: number, hasHand: boolean) => ({ landmarks: [[id, 0, 0]], hasHand })
  const ids = (seq: number[][][]) => seq.map((frame) => frame[0][0])

  test("returns every frame when no hand was ever seen", () => {
    assert.deepEqual(ids(trimActiveWordFrames([f(0, false), f(1, false)])), [0, 1])
  })

  test("keeps the hand frames plus one frame of context on each side", () => {
    const captured = [f(0, false), f(1, false), f(2, true), f(3, true), f(4, false), f(5, false)]
    assert.deepEqual(ids(trimActiveWordFrames(captured)), [1, 2, 3, 4])
  })

  test("does not run past the start or end of the clip", () => {
    const captured = [f(0, true), f(1, false), f(2, true)]
    assert.deepEqual(ids(trimActiveWordFrames(captured)), [0, 1, 2])
  })

  test("samples long clips down to 32 frames, keeping the first and last", () => {
    const captured = Array.from({ length: 90 }, (_, i) => f(i, true))
    const out = ids(trimActiveWordFrames(captured))
    assert.equal(out.length, 32)
    assert.equal(out[0], 0)
    assert.equal(out[31], 89)
    assert.ok(out.every((v, i) => i === 0 || v > out[i - 1]), "frames stay in order")
  })

  test("leaves clips of 40 frames or fewer unsampled", () => {
    const captured = Array.from({ length: 40 }, (_, i) => f(i, true))
    assert.equal(trimActiveWordFrames(captured).length, 40)
  })
})
