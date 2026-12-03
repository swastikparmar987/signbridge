/**
 * Turns MediaPipe hand results into the fixed (42, 3) frames the models expect, and measures
 * hand motion between frames. Pure functions: no React, no DOM.
 */

export interface LandmarkPoint {
  x: number
  y: number
  z?: number
}

export interface CapturedFrame {
  t: number
  landmarks: number[][]
  hasHand: boolean
  disp?: number
}

/** Last known wrist position of each hand slot, used to keep a lone hand in the slot it was in. */
export interface WristSlots {
  slot0: [number, number] | null
  slot1: [number, number] | null
  lastSeenMs: number
}

/** Wrist, index tip and middle tip (x, y) of each hand slot from the previous frame. */
export interface SlotPoints {
  slot0: number[] | null
  slot1: number[] | null
}

export const LANDMARKS_PER_HAND = 21
export const FRAME_LANDMARKS = LANDMARKS_PER_HAND * 2

/** How long a remembered two-hand layout stays valid when only one hand is visible. */
const SLOT_MEMORY_MS = 480
/** A lone hand moves to slot 1 only when it is clearly closer to the old slot-1 wrist. */
const SLOT1_DISTANCE_RATIO = 0.72
/** Motion credited to a hand that just appeared, so its first frame can start a stroke. */
const NEW_HAND_DISPLACEMENT = 0.025
/** Longest stroke sent as-is; longer ones are sampled down to 32 frames. */
const MAX_UNSAMPLED_FRAMES = 40
const SAMPLED_FRAMES = 32
const PALM_INDICES = [0, 5, 9, 13, 17]

export const EMPTY_WRIST_SLOTS: WristSlots = { slot0: null, slot1: null, lastSeenMs: 0 }

export function emptyFrame(): number[][] {
  return Array.from({ length: FRAME_LANDMARKS }, () => [0, 0, 0])
}

function writeHand(frame: number[][], hand: LandmarkPoint[], offset: number) {
  hand.forEach((pt, i) => {
    if (i < LANDMARKS_PER_HAND) frame[offset + i] = [pt.x, pt.y, pt.z || 0]
  })
}

/** Normalized palm centre of a hand, or null when the hand has too few landmarks. */
export function palmCenter(hand: LandmarkPoint[] | undefined): { x: number; y: number } | null {
  if (!hand || hand.length < 18) return null
  return {
    x: PALM_INDICES.reduce((a, i) => a + (hand[i]?.x ?? 0), 0) / PALM_INDICES.length,
    y: PALM_INDICES.reduce((a, i) => a + (hand[i]?.y ?? 0), 0) / PALM_INDICES.length
  }
}

/**
 * Packs detected hands into one 42-landmark frame. Two hands are ordered left to right; a single
 * hand keeps the slot it was in a moment ago so a two-handed sign does not flip slots mid-stroke.
 */
export function packHandsIntoFrame(
  hands: LandmarkPoint[][] | undefined,
  prev: WristSlots,
  nowMs: number
): { frame: number[][]; slots: WristSlots } {
  const frame = emptyFrame()
  if (!hands || hands.length === 0) return { frame, slots: prev }

  const detected = hands.map((landmarks) => ({
    wristX: landmarks[0]?.x ?? 0,
    wristY: landmarks[0]?.y ?? 0,
    landmarks
  }))

  if (detected.length >= 2) {
    detected.sort((a, b) => a.wristX - b.wristX)
    writeHand(frame, detected[0].landmarks, 0)
    writeHand(frame, detected[1].landmarks, LANDMARKS_PER_HAND)
    return {
      frame,
      slots: {
        slot0: [detected[0].wristX, detected[0].wristY],
        slot1: [detected[1].wristX, detected[1].wristY],
        lastSeenMs: nowMs
      }
    }
  }

  const single = detected[0]
  let useSlot1 = false
  if (prev.slot0 && prev.slot1 && nowMs - prev.lastSeenMs < SLOT_MEMORY_MS) {
    const d0 = Math.hypot(single.wristX - prev.slot0[0], single.wristY - prev.slot0[1])
    const d1 = Math.hypot(single.wristX - prev.slot1[0], single.wristY - prev.slot1[1])
    useSlot1 = d1 < d0 * SLOT1_DISTANCE_RATIO
  }
  writeHand(frame, single.landmarks, useSlot1 ? LANDMARKS_PER_HAND : 0)
  return {
    frame,
    slots: {
      slot0: useSlot1 ? prev.slot0 : [single.wristX, single.wristY],
      slot1: useSlot1 ? [single.wristX, single.wristY] : null,
      lastSeenMs: nowMs
    }
  }
}

function slotPoints(frame: number[][], offset: number): number[] | null {
  const wrist = frame[offset]
  const indexTip = frame[offset + 8]
  const middleTip = frame[offset + 12]
  if (!wrist || (wrist[0] === 0 && wrist[1] === 0 && wrist[2] === 0)) return null
  return [wrist[0], wrist[1], indexTip[0], indexTip[1], middleTip[0], middleTip[1]]
}

function maxPointShift(current: number[], previous: number[]): number {
  let shift = 0
  for (let k = 0; k < 6; k += 2) {
    shift = Math.max(shift, Math.hypot(current[k] - previous[k], current[k + 1] - previous[k + 1]))
  }
  return shift
}

/**
 * Largest movement of a wrist or fingertip since the previous frame, in normalized image units.
 * Returns the points to compare against next time.
 */
export function frameDisplacement(frame: number[][], prev: SlotPoints): { disp: number; points: SlotPoints } {
  const p0 = slotPoints(frame, 0)
  const p1 = slotPoints(frame, LANDMARKS_PER_HAND)
  let disp = 0
  if (p0) disp = Math.max(disp, prev.slot0 ? maxPointShift(p0, prev.slot0) : NEW_HAND_DISPLACEMENT)
  if (p1) disp = Math.max(disp, prev.slot1 ? maxPointShift(p1, prev.slot1) : NEW_HAND_DISPLACEMENT)
  return { disp, points: { slot0: p0, slot1: p1 } }
}

/**
 * Cuts a captured word clip down to the frames with a hand (plus one frame of context either
 * side), then samples long clips to 32 frames.
 */
export function trimActiveWordFrames(captured: Array<{ landmarks: number[][]; hasHand: boolean }>): number[][][] {
  const firstHand = captured.findIndex((f) => f.hasHand)
  if (firstHand < 0) return captured.map((f) => f.landmarks)
  let lastHand = firstHand
  for (let i = captured.length - 1; i >= firstHand; i--) {
    if (captured[i].hasHand) {
      lastHand = i
      break
    }
  }
  const start = Math.max(0, firstHand - 1)
  const end = Math.min(captured.length - 1, lastHand + 1)
  const sliced = captured.slice(start, end + 1)
  if (sliced.length <= MAX_UNSAMPLED_FRAMES) {
    return sliced.map((f) => f.landmarks)
  }
  const sampled: number[][][] = []
  for (let i = 0; i < SAMPLED_FRAMES; i++) {
    const idx = Math.min(sliced.length - 1, Math.round((i * (sliced.length - 1)) / (SAMPLED_FRAMES - 1)))
    sampled.push(sliced[idx].landmarks)
  }
  return sampled
}
