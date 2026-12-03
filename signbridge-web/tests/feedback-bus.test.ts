import { test } from "node:test"
import assert from "node:assert/strict"

import { emitFeedback, onFeedback, type FeedbackEvent } from "../lib/feedback/bus.ts"

test("delivers events to every subscriber", () => {
  const a: FeedbackEvent[] = []
  const b: FeedbackEvent[] = []
  const offA = onFeedback((e) => a.push(e))
  const offB = onFeedback((e) => b.push(e))
  emitFeedback({ type: "noSign" })
  offA()
  offB()
  assert.deepEqual(a, [{ type: "noSign" }])
  assert.deepEqual(b, [{ type: "noSign" }])
})

test("stops delivering after unsubscribe", () => {
  const seen: FeedbackEvent[] = []
  const off = onFeedback((e) => seen.push(e))
  off()
  emitFeedback({ type: "handLost" })
  assert.equal(seen.length, 0)
})

test("a failing listener never blocks the others or the caller", () => {
  const seen: FeedbackEvent[] = []
  const offBad = onFeedback(() => {
    throw new Error("broken effect")
  })
  const offGood = onFeedback((e) => seen.push(e))
  assert.doesNotThrow(() => emitFeedback({ type: "gloss", label: "Hello", confidence: 90 }))
  offBad()
  offGood()
  assert.equal(seen.length, 1)
})
