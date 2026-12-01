import { test } from "node:test"
import assert from "node:assert/strict"

import {
  analyzeDictionarySequence,
  interpolateFrameLandmarks,
  landmarks21ToHandPose,
  trailToWorldPoints
} from "../lib/landmarks-to-hand-rig.ts"

/** A plausible open right hand (21 points) with its wrist at (x, y). */
function hand(x: number, y: number): number[][] {
  const pts: number[][] = [[x, y, 0]]
  for (let finger = 0; finger < 5; finger++) {
    for (let joint = 0; joint < 4; joint++) {
      pts.push([x + (finger - 2) * 0.02, y - (joint + 1) * 0.03, -0.01 * joint])
    }
  }
  return pts
}

const EMPTY_HAND = Array.from({ length: 21 }, () => [0, 0, 0])

/** 32 frames: one active hand sliding right; the second slot is empty (zero-padded). */
function oneHandSequence(): number[][][] {
  return Array.from({ length: 32 }, (_, t) => [...hand(0.4 + t * 0.005, 0.6), ...EMPTY_HAND])
}

test("analysis picks the active slot as the primary hand", () => {
  const analysis = analyzeDictionarySequence(oneHandSequence(), false)
  assert.equal(analysis.primarySlot, 0)
  assert.equal(analysis.twoHand, false)
  assert.ok(analysis.center.every(Number.isFinite))
})

test("interpolation of an empty sequence yields no hands", () => {
  const analysis = analyzeDictionarySequence(oneHandSequence(), false)
  assert.deepEqual(interpolateFrameLandmarks([], 3.5, analysis), { slot0: null, slot1: null })
})

test("integer cursor returns that exact frame and clamps out-of-range cursors", () => {
  const frames = oneHandSequence()
  const analysis = analyzeDictionarySequence(frames, false)
  const atZero = interpolateFrameLandmarks(frames, 0, analysis)
  const beforeStart = interpolateFrameLandmarks(frames, -10, analysis)
  const afterEnd = interpolateFrameLandmarks(frames, 999, analysis)
  const last = interpolateFrameLandmarks(frames, 31, analysis)
  assert.ok(atZero.slot0 || atZero.slot1, "an active hand must be returned")
  assert.deepEqual(beforeStart, atZero)
  assert.deepEqual(afterEnd, last)
})

test("fractional cursor blends between neighbouring frames", () => {
  const frames = oneHandSequence()
  const analysis = analyzeDictionarySequence(frames, false)
  const pick = (r: ReturnType<typeof interpolateFrameLandmarks>) => (r.slot0 ?? r.slot1) as number[][]
  const a = pick(interpolateFrameLandmarks(frames, 4, analysis))[0][0]
  const b = pick(interpolateFrameLandmarks(frames, 5, analysis))[0][0]
  const mid = pick(interpolateFrameLandmarks(frames, 4.5, analysis))[0][0]
  assert.ok(Math.abs(mid - (a + b) / 2) < 1e-9)
})

test("a missing hand produces an inactive pose", () => {
  const analysis = analyzeDictionarySequence(oneHandSequence(), false)
  const pose = landmarks21ToHandPose(null, "right", analysis, 1)
  assert.equal(pose.active, false)
})

test("a real hand produces an active pose with a unit quaternion", () => {
  const analysis = analyzeDictionarySequence(oneHandSequence(), false)
  const pose = landmarks21ToHandPose(hand(0.45, 0.6), "right", analysis, 1)
  assert.equal(pose.active, true)
  assert.ok(Math.abs(pose.pivotQuat.length() - 1) < 1e-6)
  assert.ok([pose.worldPos.x, pose.worldPos.y, pose.worldPos.z].every(Number.isFinite))
})

test("trail points are centred on the sequence centre", () => {
  const analysis = analyzeDictionarySequence(oneHandSequence(), false)
  const [cx, cy, cz] = analysis.center
  const [p] = trailToWorldPoints([[cx, cy, cz]], analysis, 2)
  assert.ok(Math.abs(p.x) < 1e-9)
  assert.ok(Math.abs(p.y - 0.05) < 1e-9)
})
