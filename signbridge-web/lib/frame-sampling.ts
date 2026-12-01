/** Number of frames the recognition models expect per sign. */
export const MODEL_FRAME_COUNT = 32

/**
 * Resamples a captured landmark sequence to exactly `MODEL_FRAME_COUNT` frames
 * by nearest-index sampling, keeping the first and last captured frames.
 */
export function resampleTo32Frames(frames: number[][][]): number[][][] {
  if (frames.length === 0) return []
  const out: number[][][] = []
  const lastIdx = frames.length - 1
  for (let i = 0; i < MODEL_FRAME_COUNT; i++) {
    const idx = Math.min(lastIdx, Math.round((i * lastIdx) / (MODEL_FRAME_COUNT - 1)))
    out.push(frames[idx])
  }
  return out
}
