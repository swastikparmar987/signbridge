/**
 * Pure helpers that turn raw backend responses into what the recognition UI shows.
 * Kept free of React and browser APIs so they can be unit tested with `node --test`.
 */
import type { RecognitionMode } from "@/lib/signbridge-store"

export interface TopCandidateItem {
  gloss: string
  rawGloss: string
  confidence: number
}

export type RecognitionVocabulary = "demo" | "conversation" | "full"

/** Number of alternative candidates shown under the live prediction. */
export const TOP_CANDIDATE_LIMIT = 3

const NO_SIGN_GLOSSES = new Set(["NO_SIGN", "_NO_SIGN", "<BLANK>"])

/** Minimum gap between backend calls, per mode, so the API is not flooded at camera frame rate. */
const INFERENCE_INTERVAL_MS: Record<RecognitionMode, number> = {
  Fingerspelling: 260,
  Continuous: 210,
  Word: 480
}

function toNumber(raw: unknown): number {
  return typeof raw === "number" ? raw : parseFloat(String(raw ?? 0)) || 0
}

/** Clamps a 0–100 confidence to one decimal in [0.1, 99.9]; missing or non-positive values become 0. */
export function cleanConfidencePercentage(rawConf: unknown): number {
  const val = toNumber(rawConf)
  if (!Number.isFinite(val) || val <= 0) return 0
  return Math.min(99.9, Math.max(0.1, Number(val.toFixed(1))))
}

/** The continuous endpoint may send a 0–1 probability or a 0–100 percentage; both become a percentage. */
export function normalizeContinuousConfPct(rawConf: unknown): number {
  const val = toNumber(rawConf)
  if (!Number.isFinite(val) || val <= 0) return 0
  return cleanConfidencePercentage(val <= 1.0 ? val * 100 : val)
}

/** Which recognition vocabulary the backend should rank: demo ⊂ conversation ⊂ full. */
export function vocabularyFor(prefs: { demoMode?: boolean; conversationMode?: boolean }): RecognitionVocabulary {
  if (prefs.demoMode) return "demo"
  return prefs.conversationMode === false ? "full" : "conversation"
}

/** "HELLO2" → "Hello", "THANK_YOU" → "Thank You": drops the dataset's variant suffix and title-cases words. */
export function formatGlossLabel(gloss: string): string {
  const cleaned = gloss.trim().replace(/\d+$/g, "")
  return cleaned
    .split(/[\s_]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(" ")
}

/** Word and continuous top-k lists: formatted glosses, normalized confidence, blanks dropped. */
export function toGlossCandidates(
  rawTopK: unknown,
  normalizeConfidence: (raw: unknown) => number
): TopCandidateItem[] {
  if (!Array.isArray(rawTopK)) return []
  return rawTopK
    .slice(0, TOP_CANDIDATE_LIMIT)
    .map((item: { gloss?: unknown; confidence?: unknown } | null) => ({
      gloss: formatGlossLabel(String(item?.gloss || "")),
      rawGloss: String(item?.gloss || ""),
      confidence: normalizeConfidence(item?.confidence)
    }))
    .filter((item) => item.gloss.length > 0)
}

/** Fingerspelling top-k lists: single letters, shown as sent. */
export function toLetterCandidates(rawTopK: unknown): TopCandidateItem[] {
  if (!Array.isArray(rawTopK)) return []
  return rawTopK.slice(0, TOP_CANDIDATE_LIMIT).map((item: { char?: unknown; confidence?: unknown } | null) => ({
    gloss: String(item?.char || ""),
    rawGloss: String(item?.char || ""),
    confidence: cleanConfidencePercentage(item?.confidence)
  }))
}

/** True when the word model reports "no sign" rather than a real gloss. */
export function isNoSignPrediction(rawGloss: string, isNoSignFlag?: unknown): boolean {
  return NO_SIGN_GLOSSES.has(rawGloss.trim().toUpperCase()) || Boolean(isNoSignFlag)
}

export function inferenceIntervalMs(mode: RecognitionMode): number {
  return INFERENCE_INTERVAL_MS[mode]
}
