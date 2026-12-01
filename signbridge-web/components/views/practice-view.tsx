"use client"

import * as React from "react"
import { AnimatePresence, motion, useReducedMotion } from "framer-motion"
import {
  ArrowRight,
  Camera,
  CameraOff,
  Check,
  Flame,
  Hand,
  Loader2,
  Lock,
  RotateCcw,
  SkipForward,
  Star,
  Trophy,
  X
} from "lucide-react"
import { Dictionary3DStage } from "@/components/studio/dictionary-3d-stage"
import { useSignBridgeStore } from "@/lib/signbridge-store"
import { useHandCapture } from "@/lib/use-hand-capture"

interface LevelDef {
  id: number
  name: string
  words: string[]
}

const LEVELS: LevelDef[] = [
  { id: 1, name: "Basics", words: ["HELLO", "YES", "NO", "SORRY", "BYE", "NAME"] },
  { id: 2, name: "People", words: ["ME", "YOU", "MY", "FAMILY", "FRIEND", "TEACHER", "STUDENT", "WE"] },
  { id: 3, name: "Everyday", words: ["WATER", "EAT", "DRINK", "PHONE", "BOOK", "HOME", "SLEEP", "CAR"] },
  { id: 4, name: "Feelings & Time", words: ["HAPPY", "SAD", "TIRED", "SICK", "NOW", "LATER", "MORNING", "YESTERDAY"] }
]

const WORDS_PER_LEVEL = 5
const PASS_MARK = 3
const STORAGE_KEY = "signbridge.practice.v1"

type ResultKind = "perfect" | "close" | "miss"

interface RoundResult {
  kind: ResultKind
  predicted: string
  confidence: number
  points: number
}

interface Progress {
  unlocked: number
  stars: Record<number, number>
  bestStreak: number
}

interface SignDetail {
  gloss: string
  two_hand: boolean
  handshape?: string
  steps?: string[]
  frames: number[][][]
}

const DEFAULT_PROGRESS: Progress = { unlocked: 1, stars: {}, bestStreak: 0 }

const baseWord = (g: string) => g.trim().toUpperCase().replace(/\d+$/, "")

function shuffle<T>(arr: T[]): T[] {
  const out = [...arr]
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[out[i], out[j]] = [out[j], out[i]]
  }
  return out
}

function starsFor(correct: number): number {
  if (correct >= 5) return 3
  if (correct >= 4) return 2
  if (correct >= PASS_MARK) return 1
  return 0
}

function toPct(c: unknown): number {
  const v = Number(c ?? 0)
  if (!Number.isFinite(v)) return 0
  return v > 0 && v <= 1 ? v * 100 : v
}

export function PracticeView() {
  const prefersReduced = useReducedMotion()
  const { preferences } = useSignBridgeStore()
  const {
    videoRef,
    canvasRef,
    isCameraOn,
    setIsCameraOn,
    cameraError,
    isHandTracked,
    countdown,
    recording,
    progress: captureProgress,
    capture
  } = useHandCapture()

  const [progress, setProgress] = React.useState<Progress>(DEFAULT_PROGRESS)
  const [wordToGloss, setWordToGloss] = React.useState<Record<string, string>>({})
  const [screen, setScreen] = React.useState<"levels" | "play" | "done">("levels")
  const [level, setLevel] = React.useState<LevelDef>(LEVELS[0])
  const [words, setWords] = React.useState<string[]>([])
  const [idx, setIdx] = React.useState(0)
  const [attempt, setAttempt] = React.useState(0)
  const [phase, setPhase] = React.useState<"watch" | "capturing" | "scoring" | "result">("watch")
  const [result, setResult] = React.useState<RoundResult | null>(null)
  const [log, setLog] = React.useState<Array<{ word: string; kind: ResultKind; points: number }>>([])
  const [score, setScore] = React.useState(0)
  const [streak, setStreak] = React.useState(0)
  const [detail, setDetail] = React.useState<SignDetail | null>(null)
  const [detailLoading, setDetailLoading] = React.useState(false)

  // Load saved progress + the demo vocabulary (word -> first gloss variant)
  React.useEffect(() => {
    const t = window.setTimeout(() => {
      try {
        const raw = window.localStorage.getItem(STORAGE_KEY)
        if (raw) setProgress({ ...DEFAULT_PROGRESS, ...JSON.parse(raw) })
      } catch {
        // ignore corrupt storage
      }
    }, 0)
    fetch("/api/vocabulary/demo")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!Array.isArray(data?.glosses)) return
        const map: Record<string, string> = {}
        for (const g of (data.glosses as string[]).slice().sort()) {
          const w = baseWord(g)
          if (!map[w]) map[w] = g
        }
        setWordToGloss(map)
      })
      .catch(() => {})
    return () => window.clearTimeout(t)
  }, [])

  const saveProgress = (next: Progress) => {
    setProgress(next)
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    } catch {
      // storage full / disabled
    }
  }

  const currentWord = words[idx] ?? ""
  const currentGloss = wordToGloss[currentWord] ?? currentWord

  // Fetch the 3D demonstration for the current word
  React.useEffect(() => {
    if (screen !== "play" || !currentGloss) return
    let cancelled = false
    const t = window.setTimeout(() => {
      setDetailLoading(true)
      fetch(`/api/dictionary/sign/${encodeURIComponent(currentGloss)}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (!cancelled) setDetail(data && Array.isArray(data.frames) ? data : null)
        })
        .catch(() => {
          if (!cancelled) setDetail(null)
        })
        .finally(() => {
          if (!cancelled) setDetailLoading(false)
        })
    }, 0)
    return () => {
      cancelled = true
      window.clearTimeout(t)
    }
  }, [screen, currentGloss])

  const startLevel = (lv: LevelDef) => {
    const available = lv.words.filter((w) => Object.keys(wordToGloss).length === 0 || wordToGloss[w])
    setLevel(lv)
    setWords(shuffle(available).slice(0, WORDS_PER_LEVEL))
    setIdx(0)
    setAttempt(0)
    setPhase("watch")
    setResult(null)
    setLog([])
    setScore(0)
    setDetail(null)
    setScreen("play")
  }

  const finishLevel = (finalLog: typeof log) => {
    const correct = finalLog.filter((r) => r.kind !== "miss").length
    const stars = starsFor(correct)
    const next: Progress = {
      ...progress,
      stars: { ...progress.stars, [level.id]: Math.max(progress.stars[level.id] ?? 0, stars) },
      unlocked: stars > 0 ? Math.max(progress.unlocked, Math.min(LEVELS.length, level.id + 1)) : progress.unlocked
    }
    saveProgress(next)
    setScreen("done")
  }

  const advance = (entry: { word: string; kind: ResultKind; points: number }) => {
    const nextLog = [...log, entry]
    setLog(nextLog)
    setResult(null)
    setAttempt(0)
    setPhase("watch")
    if (idx + 1 >= words.length) {
      finishLevel(nextLog)
    } else {
      setDetail(null)
      setIdx(idx + 1)
    }
  }

  const tryIt = async () => {
    if (phase === "capturing" || phase === "scoring") return
    setResult(null)
    setPhase("capturing")
    const seq = await capture()
    if (!seq) {
      setResult({ kind: "miss", predicted: "Hands not seen", confidence: 0, points: 0 })
      setPhase("result")
      return
    }
    setPhase("scoring")
    let res: RoundResult = { kind: "miss", predicted: "—", confidence: 0, points: 0 }
    try {
      const r = await fetch("/api/predict/sequence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence: seq,
          top_k: 5,
          vocabulary: "demo",
          model_variant: preferences.modelVariant || "production_exp13",
          user_id: preferences.userId || "guest",
          personalization_enabled: false
        })
      })
      const data = await r.json().catch(() => ({}))
      const top: Array<{ gloss?: string; confidence?: number }> = Array.isArray(data?.top_k) ? data.top_k : []
      const target = baseWord(currentWord)
      const rank = top.findIndex((c) => baseWord(String(c.gloss || "")) === target)
      const topGloss = baseWord(String(top[0]?.gloss || data?.predicted_gloss || ""))
      const conf = toPct(top[rank]?.confidence ?? data?.confidence)
      if (data?.is_no_sign && rank !== 0) {
        res = { kind: "miss", predicted: "No sign detected", confidence: 0, points: 0 }
      } else if (rank === 0) {
        res = { kind: "perfect", predicted: target, confidence: conf, points: 100 + Math.round(conf / 5) }
      } else if (rank > 0 && rank < 3) {
        res = { kind: "close", predicted: topGloss, confidence: conf, points: 50 }
      } else {
        res = { kind: "miss", predicted: topGloss || "—", confidence: toPct(top[0]?.confidence), points: 0 }
      }
    } catch {
      res = { kind: "miss", predicted: "Server unreachable", confidence: 0, points: 0 }
    }
    setResult(res)
    setPhase("result")
    if (res.kind === "miss") {
      setStreak(0)
    } else {
      setScore((s) => s + res.points)
      const nextStreak = streak + 1
      setStreak(nextStreak)
      if (nextStreak > progress.bestStreak) saveProgress({ ...progress, bestStreak: nextStreak })
    }
  }

  const cameraBlocked = !isCameraOn || Boolean(cameraError)
  const busy = phase === "capturing" || phase === "scoring"

  // ---------------------------------------------------------------- Level select
  if (screen === "levels") {
    return (
      <div className="w-full max-w-4xl mx-auto flex flex-col gap-6 pb-12">
        <header className="flex flex-wrap items-end justify-between gap-3 px-1">
          <div>
            <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-[#FAF6F0]">Practice ASL</h1>
            <p className="text-sm text-[#ACA5BC] mt-0.5">
              Watch the sign, copy it on camera, and SignBridge scores you. Pass {PASS_MARK} of {WORDS_PER_LEVEL} to
              unlock the next level.
            </p>
          </div>
          <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-[#1D1829] px-4 py-2 text-sm font-bold text-[#FAF6F0]">
            <Flame className="w-4 h-4 text-orange-400" />
            Best streak {progress.bestStreak}
          </div>
        </header>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {LEVELS.map((lv) => {
            const locked = lv.id > progress.unlocked
            const stars = progress.stars[lv.id] ?? 0
            return (
              <button
                key={lv.id}
                type="button"
                disabled={locked}
                onClick={() => startLevel(lv)}
                className={`group text-left rounded-[24px] border p-5 transition cursor-pointer disabled:cursor-not-allowed ${
                  locked
                    ? "border-white/8 bg-[#16121F]/70 opacity-60"
                    : "border-white/10 bg-[#1B1628]/90 hover:border-amber-400/50 hover:bg-[#211B30]"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-amber-300">Level {lv.id}</span>
                  {locked ? (
                    <Lock className="w-4 h-4 text-[#7E7890]" />
                  ) : (
                    <span className="flex gap-0.5">
                      {[1, 2, 3].map((s) => (
                        <Star
                          key={s}
                          className={`w-4 h-4 ${s <= stars ? "fill-amber-400 text-amber-400" : "text-white/20"}`}
                        />
                      ))}
                    </span>
                  )}
                </div>
                <div className="mt-2 text-xl font-extrabold text-[#FAF6F0]">{lv.name}</div>
                <div className="mt-1 text-xs text-[#ACA5BC] truncate">{lv.words.join(" · ")}</div>
                {!locked && (
                  <div className="mt-4 inline-flex items-center gap-1.5 text-sm font-bold text-amber-200 group-hover:gap-2.5 transition-all">
                    {stars > 0 ? "Play again" : "Start"} <ArrowRight className="w-4 h-4" />
                  </div>
                )}
              </button>
            )
          })}
        </div>
      </div>
    )
  }

  // ---------------------------------------------------------------- Level complete
  if (screen === "done") {
    const correct = log.filter((r) => r.kind !== "miss").length
    const stars = starsFor(correct)
    const nextLevel = LEVELS.find((l) => l.id === level.id + 1)
    return (
      <div className="w-full max-w-xl mx-auto flex flex-col items-center gap-6 pb-12 pt-4 text-center">
        <motion.div
          initial={prefersReduced ? false : { scale: 0.6, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          className="flex h-20 w-20 items-center justify-center rounded-full bg-amber-400/15 border border-amber-400/40"
        >
          <Trophy className="w-10 h-10 text-amber-300" />
        </motion.div>
        <div>
          <h1 className="text-3xl font-extrabold text-[#FAF6F0]">
            {stars > 0 ? `Level ${level.id} complete!` : "Almost there"}
          </h1>
          <p className="text-sm text-[#ACA5BC] mt-1">
            {correct} of {words.length} signs correct · {score} points
          </p>
        </div>
        <div className="flex gap-2">
          {[1, 2, 3].map((s) => (
            <motion.span
              key={s}
              initial={prefersReduced ? false : { scale: 0, rotate: -30 }}
              animate={{ scale: 1, rotate: 0 }}
              transition={{ delay: 0.15 * s }}
            >
              <Star className={`w-10 h-10 ${s <= stars ? "fill-amber-400 text-amber-400" : "text-white/15"}`} />
            </motion.span>
          ))}
        </div>
        <div className="w-full rounded-[22px] border border-white/10 bg-[#1B1628]/90 divide-y divide-white/8">
          {log.map((r) => (
            <div key={r.word} className="flex items-center justify-between px-5 py-3">
              <span className="font-mono font-extrabold text-[#FAF6F0]">{r.word}</span>
              <span
                className={`inline-flex items-center gap-1.5 text-sm font-bold ${
                  r.kind === "perfect" ? "text-emerald-300" : r.kind === "close" ? "text-amber-300" : "text-rose-300"
                }`}
              >
                {r.kind === "miss" ? <X className="w-4 h-4" /> : <Check className="w-4 h-4" />}
                {r.kind === "perfect" ? "Perfect" : r.kind === "close" ? "Close" : "Missed"} · +{r.points}
              </span>
            </div>
          ))}
        </div>
        <div className="flex flex-wrap justify-center gap-2">
          <button
            type="button"
            onClick={() => startLevel(level)}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#1D1829] border border-white/10 text-sm font-bold text-[#FAF6F0] hover:bg-[#251F35] cursor-pointer"
          >
            <RotateCcw className="w-4 h-4" /> Replay
          </button>
          {stars > 0 && nextLevel ? (
            <button
              type="button"
              onClick={() => startLevel(nextLevel)}
              className="sb-orange-pill inline-flex items-center gap-2 px-6 py-2.5 rounded-full text-sm font-bold text-white cursor-pointer"
            >
              Next level <ArrowRight className="w-4 h-4" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setScreen("levels")}
              className="sb-orange-pill inline-flex items-center gap-2 px-6 py-2.5 rounded-full text-sm font-bold text-white cursor-pointer"
            >
              All levels <ArrowRight className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    )
  }

  // ---------------------------------------------------------------- Playing
  const canRetry = result?.kind === "miss" && attempt === 0
  return (
    <div className="w-full flex flex-col gap-4 pb-12">
      {/* HUD */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-[20px] border border-white/10 bg-[#1B1628]/90 px-4 sm:px-5 py-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setScreen("levels")}
            disabled={busy}
            className="text-xs font-bold text-[#ACA5BC] hover:text-amber-300 disabled:opacity-45 cursor-pointer"
          >
            ← Levels
          </button>
          <span className="text-sm font-extrabold text-[#FAF6F0]">
            Level {level.id} · {level.name}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          {words.map((w, i) => {
            const done = log[i]
            return (
              <span
                key={w}
                className={`h-2.5 w-7 rounded-full ${
                  done
                    ? done.kind === "miss"
                      ? "bg-rose-400/70"
                      : "bg-emerald-400"
                    : i === idx
                      ? "bg-amber-400"
                      : "bg-white/15"
                }`}
              />
            )
          })}
        </div>
        <div className="flex items-center gap-4 text-sm font-bold">
          <span className="text-[#FAF6F0] tabular-nums">{score} pts</span>
          <span className="inline-flex items-center gap-1 text-orange-300 tabular-nums">
            <Flame className="w-4 h-4" /> {streak}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Watch */}
        <section className="sb-surface-card rounded-[24px] p-4 flex flex-col gap-3">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-amber-300">1 · Watch</span>
            <span className="text-xs text-[#7E7890]">
              Word {idx + 1} of {words.length}
            </span>
          </div>
          <div className="text-4xl sm:text-5xl font-extrabold tracking-tight text-[#FAF6F0]">{currentWord}</div>
          <div className="h-[340px] sm:h-[380px] rounded-[18px] overflow-hidden">
            <Dictionary3DStage
              gloss={currentGloss}
              twoHand={detail?.two_hand ?? false}
              frames={detail?.frames ?? []}
              handshape={detail?.handshape}
              isLoading={detailLoading}
            />
          </div>
          {detail?.steps && detail.steps.length > 0 && (
            <ol className="space-y-1 text-xs text-[#C8C2D6] list-decimal pl-4">
              {detail.steps.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ol>
          )}
        </section>

        {/* Your turn */}
        <section className="sb-surface-card rounded-[24px] p-4 flex flex-col gap-3">
          <span className="text-[11px] font-bold uppercase tracking-wider text-amber-300">2 · Your turn</span>
          <div className="relative aspect-video w-full rounded-[18px] bg-[#120F1B] border border-white/10 overflow-hidden">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full object-cover scale-x-[-1] ${cameraBlocked ? "opacity-0" : "opacity-100"}`}
            />
            <canvas
              ref={canvasRef}
              className={`pointer-events-none absolute inset-0 w-full h-full object-cover scale-x-[-1] ${
                cameraBlocked ? "opacity-0" : "opacity-100"
              }`}
            />
            <div className="absolute top-3 left-3 z-10 inline-flex items-center gap-2 px-3 py-1 rounded-full bg-black/65 backdrop-blur-md text-white text-xs font-bold border border-white/15">
              <Hand className={`w-3.5 h-3.5 ${isHandTracked ? "text-[#1FA968]" : "text-white/50"}`} />
              <span>{isHandTracked ? "Hands detected" : "Show your hands"}</span>
            </div>
            <button
              type="button"
              onClick={() => setIsCameraOn((v) => !v)}
              aria-label={isCameraOn ? "Pause camera" : "Resume camera"}
              className="absolute top-3 right-3 z-10 p-2 rounded-full bg-black/65 border border-white/15 text-white/85 hover:text-white cursor-pointer"
            >
              {isCameraOn ? <CameraOff className="w-4 h-4" /> : <Camera className="w-4 h-4" />}
            </button>
            {cameraBlocked && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center text-white">
                <CameraOff className="w-8 h-8 text-amber-300 mb-2" />
                <p className="text-sm text-white/80">{cameraError || "Camera paused"}</p>
              </div>
            )}
            {countdown !== null && (
              <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-black/35">
                <motion.span
                  key={countdown}
                  initial={prefersReduced ? false : { scale: 1.6, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  className="text-8xl font-extrabold text-white drop-shadow-lg tabular-nums"
                >
                  {countdown}
                </motion.span>
                <span className="mt-2 text-sm font-bold text-white/85">Get ready…</span>
              </div>
            )}
            {recording && (
              <div className="absolute bottom-4 inset-x-6 z-20 p-3 rounded-2xl bg-black/80 border border-amber-400 text-white space-y-1.5">
                <div className="flex items-center justify-between text-xs font-bold">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-[#EF4444] animate-pulse" /> Sign “{currentWord}” now…
                  </span>
                  <span className="font-mono tabular-nums">{captureProgress}%</span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-white/20 overflow-hidden">
                  <div className="h-full bg-[#E5560B] transition-all duration-75" style={{ width: `${captureProgress}%` }} />
                </div>
              </div>
            )}
            {phase === "scoring" && (
              <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 inline-flex items-center gap-2 px-4 py-2 rounded-full bg-black/80 text-white text-xs font-bold border border-white/15">
                <Loader2 className="w-4 h-4 animate-spin" /> Scoring…
              </div>
            )}
          </div>

          {/* Result */}
          <AnimatePresence mode="wait">
            {result && phase === "result" && (
              <motion.div
                key={`${idx}-${attempt}-${result.kind}`}
                initial={prefersReduced ? false : { y: 12, opacity: 0, scale: 0.97 }}
                animate={{ y: 0, opacity: 1, scale: 1 }}
                exit={{ opacity: 0 }}
                className={`relative overflow-hidden rounded-2xl border p-4 ${
                  result.kind === "perfect"
                    ? "border-emerald-400/40 bg-emerald-500/12"
                    : result.kind === "close"
                      ? "border-amber-400/40 bg-amber-400/10"
                      : "border-rose-400/35 bg-rose-500/10"
                }`}
              >
                {result.kind === "perfect" && !prefersReduced && (
                  <div aria-hidden="true" className="pointer-events-none absolute inset-0">
                    {Array.from({ length: 14 }).map((_, i) => (
                      <motion.span
                        key={i}
                        className="absolute left-1/2 top-1/2 h-2 w-2 rounded-full"
                        style={{ background: ["#FBBF24", "#34D399", "#FB7185", "#60A5FA"][i % 4] }}
                        initial={{ x: 0, y: 0, opacity: 1 }}
                        animate={{
                          x: Math.cos((i / 14) * Math.PI * 2) * 160,
                          y: Math.sin((i / 14) * Math.PI * 2) * 60,
                          opacity: 0
                        }}
                        transition={{ duration: 0.9, ease: "easeOut" }}
                      />
                    ))}
                  </div>
                )}
                <div className="relative flex items-center justify-between gap-3">
                  <div>
                    <div
                      className={`text-2xl font-extrabold ${
                        result.kind === "perfect"
                          ? "text-emerald-300"
                          : result.kind === "close"
                            ? "text-amber-300"
                            : "text-rose-300"
                      }`}
                    >
                      {result.kind === "perfect" ? "Perfect!" : result.kind === "close" ? "Close!" : "Not quite"}
                    </div>
                    <div className="text-xs text-[#C8C2D6] mt-0.5">
                      {result.kind === "perfect"
                        ? `SignBridge saw ${currentWord} (${Math.round(result.confidence)}%)`
                        : result.kind === "close"
                          ? `It was in the top 3, but looked more like ${result.predicted}`
                          : `SignBridge saw: ${result.predicted}`}
                    </div>
                  </div>
                  {result.points > 0 && (
                    <span className="text-xl font-extrabold text-[#FAF6F0] tabular-nums">+{result.points}</span>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Actions */}
          <div className="flex flex-wrap items-center justify-between gap-2 mt-auto">
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setStreak(0)
                advance({ word: currentWord, kind: "miss", points: 0 })
              }}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-full text-sm font-bold text-[#ACA5BC] hover:text-[#FAF6F0] disabled:opacity-45 cursor-pointer"
            >
              <SkipForward className="w-4 h-4" /> Skip
            </button>

            {phase === "result" && result && !canRetry ? (
              <button
                type="button"
                onClick={() => advance({ word: currentWord, kind: result.kind, points: result.points })}
                className="sb-orange-pill inline-flex items-center gap-2 px-6 py-3 rounded-full text-sm font-bold text-white cursor-pointer"
              >
                {idx + 1 >= words.length ? "Finish level" : "Next sign"} <ArrowRight className="w-4 h-4" />
              </button>
            ) : (
              <motion.button
                type="button"
                whileTap={prefersReduced ? undefined : { scale: 0.97 }}
                disabled={busy || cameraBlocked}
                onClick={() => {
                  if (canRetry) setAttempt(1)
                  void tryIt()
                }}
                className="sb-orange-pill inline-flex items-center gap-2 px-6 py-3 rounded-full text-sm font-bold text-white disabled:opacity-45 cursor-pointer"
              >
                {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <span className="h-2.5 w-2.5 rounded-full bg-white" />}
                {canRetry ? "Try again" : "I'm ready"}
              </motion.button>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
