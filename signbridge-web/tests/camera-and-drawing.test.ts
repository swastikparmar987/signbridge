import { describe, test } from "node:test"
import assert from "node:assert/strict"

import { toCameraError } from "../lib/recognition/camera-error.ts"
import { drawHandSkeleton, HAND_CONNECTIONS } from "../lib/recognition/draw-hands.ts"

describe("toCameraError", () => {
  const named = (name: string, message = "") => Object.assign(new Error(message), { name })

  test("maps permission failures from every browser", () => {
    for (const name of ["NotAllowedError", "PermissionDeniedError"]) {
      assert.equal(toCameraError(named(name)).code, "permission-denied", name)
    }
  })

  test("maps a missing webcam", () => {
    for (const name of ["NotFoundError", "DevicesNotFoundError"]) {
      assert.equal(toCameraError(named(name)).code, "not-found", name)
    }
  })

  test("maps a camera held by another app", () => {
    for (const name of ["NotReadableError", "TrackStartError"]) {
      assert.equal(toCameraError(named(name)).code, "device-busy", name)
    }
  })

  test("keeps the browser's message for anything else", () => {
    assert.deepEqual(toCameraError(named("OverconstrainedError", "No 4K camera")), {
      code: "unknown",
      message: "No 4K camera"
    })
  })

  test("never throws on odd values", () => {
    for (const err of [null, undefined, "boom", 42, {}]) {
      assert.equal(toCameraError(err).code, "unknown")
      assert.ok(toCameraError(err).message.length > 0)
    }
  })
})

/** Records canvas calls so drawing can be checked without a browser. */
function recordingContext() {
  const calls: string[] = []
  const ctx = {
    shadowColor: "",
    shadowBlur: 0,
    strokeStyle: "" as string,
    fillStyle: "" as string,
    lineWidth: 0,
    lineCap: "butt" as CanvasLineCap,
    lineJoin: "miter" as CanvasLineJoin,
    clearRect: (...args: number[]) => calls.push(`clearRect:${args.join(",")}`),
    save: () => calls.push("save"),
    restore: () => calls.push("restore"),
    beginPath: () => calls.push("beginPath"),
    moveTo: (x: number, y: number) => calls.push(`moveTo:${x},${y}`),
    lineTo: (x: number, y: number) => calls.push(`lineTo:${x},${y}`),
    stroke: () => calls.push("stroke"),
    arc: () => calls.push("arc"),
    fill: () => calls.push("fill")
  }
  return { ctx: ctx as unknown as CanvasRenderingContext2D, calls }
}

const hand = () => Array.from({ length: 21 }, (_, i) => ({ x: i / 20, y: 0.5 }))

describe("drawHandSkeleton", () => {
  test("only clears the overlay when no hand is visible", () => {
    const { ctx, calls } = recordingContext()
    drawHandSkeleton(ctx, 640, 480, undefined, false)
    assert.deepEqual(calls, ["clearRect:0,0,640,480"])
  })

  test("draws every bone and joint, scaled to the canvas", () => {
    const { ctx, calls } = recordingContext()
    drawHandSkeleton(ctx, 200, 100, [hand()], false)
    const boneStrokes = calls.filter((c) => c.startsWith("lineTo")).length
    assert.equal(boneStrokes, HAND_CONNECTIONS.length)
    assert.equal(calls.filter((c) => c === "fill").length, 21)
    // 21 joints plus a halo ring on each of the 5 fingertips
    assert.equal(calls.filter((c) => c === "arc").length, 26)
    assert.ok(calls.includes("moveTo:0,50"), "wrist is drawn at its pixel position")
    assert.equal(calls[1], "save")
    assert.equal(calls.at(-1), "restore")
  })

  test("brightens the skeleton while a sign is being captured", () => {
    const calm = recordingContext()
    drawHandSkeleton(calm.ctx, 10, 10, [hand()], false)
    const energized = recordingContext()
    drawHandSkeleton(energized.ctx, 10, 10, [hand()], true)
    assert.ok(energized.ctx.shadowBlur > calm.ctx.shadowBlur)
    assert.ok(energized.ctx.lineWidth > calm.ctx.lineWidth)
  })

  test("skips bones whose landmarks are missing", () => {
    const { ctx, calls } = recordingContext()
    drawHandSkeleton(ctx, 10, 10, [hand().slice(0, 5)], false)
    const drawnBones = HAND_CONNECTIONS.filter(([s, e]) => s < 5 && e < 5).length
    assert.equal(calls.filter((c) => c.startsWith("lineTo")).length, drawnBones)
  })
})
