/** Draws the glowing amber hand skeleton over the camera preview. */
import type { LandmarkPoint } from "./frames"

export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
]

const FINGERTIPS = new Set([4, 8, 12, 16, 20])

type Ctx = Pick<
  CanvasRenderingContext2D,
  | "clearRect"
  | "save"
  | "restore"
  | "beginPath"
  | "moveTo"
  | "lineTo"
  | "stroke"
  | "arc"
  | "fill"
  | "shadowColor"
  | "shadowBlur"
  | "strokeStyle"
  | "fillStyle"
  | "lineWidth"
  | "lineCap"
  | "lineJoin"
>

/**
 * Clears the overlay and, when hands are present, draws bones and joints scaled to the canvas.
 * `energized` brightens the skeleton while a sign is being captured.
 */
export function drawHandSkeleton(
  ctx: Ctx,
  width: number,
  height: number,
  hands: LandmarkPoint[][] | undefined,
  energized: boolean
) {
  ctx.clearRect(0, 0, width, height)
  if (!hands || hands.length === 0) return

  const boneColor = energized ? "rgba(255, 166, 109, 1)" : "rgba(255, 138, 61, 0.92)"
  const boneWidth = energized ? 3.4 : 2.6
  ctx.save()
  ctx.shadowColor = energized ? "rgba(255, 166, 109, 0.95)" : "rgba(255, 138, 61, 0.75)"
  ctx.shadowBlur = energized ? 18 : 10
  ctx.strokeStyle = boneColor
  ctx.lineWidth = boneWidth
  ctx.lineCap = "round"
  ctx.lineJoin = "round"
  for (const hand of hands) {
    for (const [s, e] of HAND_CONNECTIONS) {
      const p1 = hand[s]
      const p2 = hand[e]
      if (!p1 || !p2) continue
      ctx.beginPath()
      ctx.moveTo(p1.x * width, p1.y * height)
      ctx.lineTo(p2.x * width, p2.y * height)
      ctx.stroke()
    }
    hand.forEach((pt, idx) => {
      const tip = FINGERTIPS.has(idx)
      ctx.beginPath()
      ctx.arc(pt.x * width, pt.y * height, idx === 0 ? 5.2 : tip ? 4.8 : 3.4, 0, 2 * Math.PI)
      ctx.fillStyle = idx === 0 ? "#FB6A18" : tip ? (energized ? "#FFFFFF" : "#FFE7B3") : "#FFF8EB"
      ctx.fill()
      if (tip) {
        ctx.beginPath()
        ctx.arc(pt.x * width, pt.y * height, energized ? 9 : 7, 0, 2 * Math.PI)
        ctx.strokeStyle = energized ? "rgba(255, 166, 109, 0.6)" : "rgba(255, 138, 61, 0.35)"
        ctx.lineWidth = 1.4
        ctx.stroke()
        ctx.strokeStyle = boneColor
        ctx.lineWidth = boneWidth
      }
    })
  }
  ctx.restore()
}
