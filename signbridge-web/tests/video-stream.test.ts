import { test } from "node:test"
import assert from "node:assert/strict"

import { ensureVideoStream } from "../lib/video-stream.ts"

function fakeVideo(readyState = 0) {
  let plays = 0
  const video = {
    srcObject: null as unknown,
    muted: false,
    playsInline: false,
    paused: true,
    readyState,
    play() {
      plays++
      this.paused = false
      return Promise.resolve()
    }
  }
  return { video, plays: () => plays }
}

const stream = {} as MediaStream

test("does nothing without a video element or stream", () => {
  assert.equal(ensureVideoStream(null, stream), false)
  assert.equal(ensureVideoStream(fakeVideo().video as unknown as HTMLVideoElement, null), false)
})

test("attaches the stream to a freshly mounted, empty video element", () => {
  const { video, plays } = fakeVideo()
  assert.equal(ensureVideoStream(video as unknown as HTMLVideoElement, stream), true)
  assert.equal(video.srcObject, stream)
  assert.equal(video.muted, true)
  assert.equal(plays(), 1)
})

test("is a no-op once the element is already playing the stream", () => {
  const { video, plays } = fakeVideo(4)
  ensureVideoStream(video as unknown as HTMLVideoElement, stream)
  ensureVideoStream(video as unknown as HTMLVideoElement, stream)
  ensureVideoStream(video as unknown as HTMLVideoElement, stream)
  assert.equal(plays(), 1)
})

test("resumes a paused element that already holds the stream", () => {
  const { video, plays } = fakeVideo(4)
  ensureVideoStream(video as unknown as HTMLVideoElement, stream)
  video.paused = true
  ensureVideoStream(video as unknown as HTMLVideoElement, stream)
  assert.equal(plays(), 2)
})
