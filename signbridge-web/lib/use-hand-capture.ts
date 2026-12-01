"use client"

import * as React from "react"
import {
  clearMediaPipeHandsListener,
  getSharedMediaPipeHands,
  MediaPipeHandsResults,
  sendVideoFrameToSharedHands,
  setMediaPipeHandsListener
} from "@/lib/mediapipe-hands"

const HANDS_OPTIONS = {
  maxNumHands: 2,
  modelComplexity: 1,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5
}

const CAPTURE_MS = 2200
const COUNTDOWN_STEP_MS = 700
const MIN_FRAMES = 10

export function resampleTo32Frames(frames: number[][][]): number[][][] {
  const out: number[][][] = []
  const lastIdx = Math.max(0, frames.length - 1)
  for (let i = 0; i < 32; i++) {
    const idx = Math.min(lastIdx, Math.round((i * lastIdx) / 31))
    out.push(frames[idx])
  }
  return out
}

/**
 * Webcam + MediaPipe hands with a timed sign capture.
 * `capture()` runs a 3-2-1 countdown, records 2.2s of two-hand landmarks and resolves
 * to 32 resampled frames of shape (42, 3), or null if too few frames were tracked.
 */
export function useHandCapture() {
  const videoRef = React.useRef<HTMLVideoElement | null>(null)
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null)
  const [isCameraOn, setIsCameraOn] = React.useState(true)
  const [cameraError, setCameraError] = React.useState<string | null>(null)
  const [isHandTracked, setIsHandTracked] = React.useState(false)
  const [countdown, setCountdown] = React.useState<number | null>(null)
  const [recording, setRecording] = React.useState(false)
  const [progress, setProgress] = React.useState(0)

  const recordingRef = React.useRef(false)
  const framesRef = React.useRef<number[][][]>([])
  const timersRef = React.useRef<number[]>([])

  const onResults = React.useCallback((results: MediaPipeHandsResults) => {
    const hands = results.multiHandLandmarks || []
    const canvas = canvasRef.current
    const video = videoRef.current
    if (canvas && video && video.videoWidth > 0) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }
      const ctx = canvas.getContext("2d")
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height)
        hands.forEach((landmarks) => {
          landmarks.forEach((pt, idx) => {
            const isTip = [4, 8, 12, 16, 20].includes(idx)
            ctx.beginPath()
            ctx.arc(pt.x * canvas.width, pt.y * canvas.height, isTip ? 4.5 : 3, 0, Math.PI * 2)
            ctx.fillStyle = isTip ? "#FF7900" : "#FFFFFF"
            ctx.fill()
          })
        })
      }
    }
    setIsHandTracked(hands.length > 0)

    if (recordingRef.current) {
      const frame: number[][] = Array.from({ length: 42 }, () => [0, 0, 0])
      for (let h = 0; h < Math.min(2, hands.length); h++) {
        const lm = hands[h]
        for (let i = 0; i < Math.min(21, lm.length); i++) {
          frame[h * 21 + i] = [lm[i].x, lm[i].y, lm[i].z ?? 0]
        }
      }
      framesRef.current.push(frame)
    }
  }, [])

  React.useEffect(() => {
    if (!isCameraOn) return
    let alive = true
    let rafId: number | null = null
    let stream: MediaStream | null = null
    let busy = false
    let lastSent = 0

    const start = async () => {
      try {
        setCameraError(null)
        setMediaPipeHandsListener(onResults)
        await getSharedMediaPipeHands(HANDS_OPTIONS)
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
          audio: false
        })
        if (!alive) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        const video = videoRef.current
        if (video) {
          video.srcObject = stream
          await video.play().catch(() => {})
        }
        const loop = async () => {
          if (!alive) return
          const now = performance.now()
          const v = videoRef.current
          if (!busy && v && v.readyState >= 2 && now - lastSent >= 34) {
            busy = true
            lastSent = now
            try {
              await sendVideoFrameToSharedHands(v, HANDS_OPTIONS)
            } catch {
              // skip frame
            } finally {
              busy = false
            }
          }
          rafId = requestAnimationFrame(loop)
        }
        rafId = requestAnimationFrame(loop)
      } catch (err) {
        if (alive) setCameraError(err instanceof Error ? err.message : "Camera unavailable")
      }
    }
    void start()

    return () => {
      alive = false
      if (rafId) cancelAnimationFrame(rafId)
      clearMediaPipeHandsListener(onResults)
      stream?.getTracks().forEach((t) => t.stop())
      setIsHandTracked(false)
    }
  }, [isCameraOn, onResults])

  React.useEffect(
    () => () => {
      timersRef.current.forEach((t) => window.clearInterval(t))
      recordingRef.current = false
    },
    []
  )

  const capture = React.useCallback((): Promise<number[][][] | null> => {
    return new Promise((resolve) => {
      let n = 3
      setCountdown(n)
      const cd = window.setInterval(() => {
        n -= 1
        if (n > 0) {
          setCountdown(n)
          return
        }
        window.clearInterval(cd)
        setCountdown(null)
        framesRef.current = []
        recordingRef.current = true
        setRecording(true)
        setProgress(0)
        let startedAt: number | null = null
        const tick = window.setInterval(() => {
          const now = performance.now()
          if (startedAt === null) startedAt = now
          const pct = Math.min(100, Math.round(((now - startedAt) / CAPTURE_MS) * 100))
          setProgress(pct)
          if (pct < 100) return
          window.clearInterval(tick)
          recordingRef.current = false
          setRecording(false)
          setProgress(0)
          const raw = framesRef.current
          resolve(raw.length >= MIN_FRAMES ? resampleTo32Frames(raw) : null)
        }, 80)
        timersRef.current.push(tick)
      }, COUNTDOWN_STEP_MS)
      timersRef.current.push(cd)
    })
  }, [])

  return {
    videoRef,
    canvasRef,
    isCameraOn,
    setIsCameraOn,
    cameraError,
    isHandTracked,
    countdown,
    recording,
    progress,
    capture
  }
}
