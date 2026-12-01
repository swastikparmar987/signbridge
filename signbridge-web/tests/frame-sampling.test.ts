import { test } from "node:test"
import assert from "node:assert/strict"

import { MODEL_FRAME_COUNT, resampleTo32Frames } from "../lib/frame-sampling.ts"

const frame = (id: number): number[][] => [[id, id, id]]

test("returns an empty sequence when nothing was captured", () => {
  assert.deepEqual(resampleTo32Frames([]), [])
})

test("always produces exactly 32 frames", () => {
  for (const n of [1, 10, 31, 32, 33, 90]) {
    const input = Array.from({ length: n }, (_, i) => frame(i))
    assert.equal(resampleTo32Frames(input).length, MODEL_FRAME_COUNT)
  }
})

test("keeps the first and last captured frames", () => {
  const input = Array.from({ length: 75 }, (_, i) => frame(i))
  const out = resampleTo32Frames(input)
  assert.deepEqual(out[0], frame(0))
  assert.deepEqual(out[MODEL_FRAME_COUNT - 1], frame(74))
})

test("is the identity for an already 32-frame sequence", () => {
  const input = Array.from({ length: 32 }, (_, i) => frame(i))
  assert.deepEqual(resampleTo32Frames(input), input)
})

test("preserves temporal order", () => {
  const input = Array.from({ length: 50 }, (_, i) => frame(i))
  const ids = resampleTo32Frames(input).map((f) => f[0][0])
  for (let i = 1; i < ids.length; i++) assert.ok(ids[i] >= ids[i - 1])
})
