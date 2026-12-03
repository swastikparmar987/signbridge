/**
 * Hands-free word mode: decides when a sign starts and ends from hand motion alone, so the
 * signer does not have to press a button for every word. Pure functions over plain state.
 */
import type { CapturedFrame } from "./frames"

export interface WordStrokeState {
  inStroke: boolean
  frames: CapturedFrame[]
  startMs: number
  lastMotionMs: number
  lastHandMs: number
  cooldownUntilMs: number
}

/** Motion (normalized image units per frame) that starts a stroke. */
export const STROKE_START_DISPLACEMENT = 0.014
/** Motion that counts as "still moving" once a stroke has started. */
export const STROKE_MOTION_DISPLACEMENT = 0.011
/** Pause after a stroke ends before another can start, so one sign is not read twice. */
export const STROKE_COOLDOWN_MS = 650
/** A stroke longer than this many frames is abandoned as noise. */
export const STROKE_ABANDON_FRAMES = 72

const HAND_DROP_PAUSE_MS = 380
const HOLD_PAUSE_MS = 460
const MIN_STROKE_MS = 520
const MAX_STROKE_FRAMES = 64
const MAX_STROKE_MS = 1800
const TRAILING_FRAMES_MS = 120
const MIN_FRAMES_FOR_PREDICTION = 5

export function createWordStrokeState(cooldownUntilMs = 0): WordStrokeState {
  return { inStroke: false, frames: [], startMs: 0, lastMotionMs: 0, lastHandMs: 0, cooldownUntilMs }
}

export function shouldStartStroke(
  state: WordStrokeState,
  hasHands: boolean,
  disp: number,
  nowMs: number,
  isBusy: boolean
): boolean {
  return (
    !state.inStroke && hasHands && disp >= STROKE_START_DISPLACEMENT && nowMs >= state.cooldownUntilMs && !isBusy
  )
}

/** A stroke ends when the hand leaves, holds still, or the sign runs too long. */
export function isStrokeComplete(state: WordStrokeState, hasHands: boolean, nowMs: number): boolean {
  const activeCount = state.frames.reduce((acc, f) => acc + (f.hasHand ? 1 : 0), 0)
  const handDroppedPause = !hasHands && nowMs - state.lastHandMs >= HAND_DROP_PAUSE_MS && activeCount >= 5
  const holdPause =
    hasHands && nowMs - state.lastMotionMs >= HOLD_PAUSE_MS && nowMs - state.startMs >= MIN_STROKE_MS && activeCount >= 6
  const maxLenReached = state.frames.length >= MAX_STROKE_FRAMES || nowMs - state.startMs >= MAX_STROKE_MS
  return handDroppedPause || holdPause || maxLenReached
}

/** The stroke's frames up to shortly after the last motion, dropping the idle tail. */
export function strokeFramesToPredict(state: WordStrokeState): CapturedFrame[] {
  const cutoffMs = Math.max(state.lastMotionMs, state.lastHandMs) + TRAILING_FRAMES_MS
  const strokeFrames = state.frames.filter((f) => f.t <= cutoffMs)
  return strokeFrames.length >= MIN_FRAMES_FOR_PREDICTION ? strokeFrames : [...state.frames]
}
