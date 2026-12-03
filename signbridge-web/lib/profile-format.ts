/** Display helpers for the learner profile and session history. No React, so they can be unit tested. */

export const DEFAULT_DISPLAY_NAME = "Learner"

export function createFreshUserId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `sb_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`
  }
  const timePart = Date.now().toString(36)
  const randPart = Math.random().toString(36).slice(2, 8)
  return `sb_${timePart}${randPart}`.slice(0, 24)
}

/** Two-letter avatar initials; "SB" when the learner has not set a name. */
export function getDisplayInitials(displayName?: string): string {
  const cleaned = (displayName || "").trim()
  if (!cleaned || cleaned === DEFAULT_DISPLAY_NAME) return "SB"
  const parts = cleaned.split(/\s+/).filter(Boolean)
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase()
  }
  return cleaned.slice(0, 2).toUpperCase()
}

/**
 * Time-of-day greeting. During server rendering there is no reliable local clock, so `now` is
 * null and a neutral greeting is used instead.
 */
export function getTimeGreetingForName(
  displayName?: string,
  now: Date | null = typeof window === "undefined" ? null : new Date()
): string {
  const cleaned = (displayName || "").trim()
  const suffix = cleaned && cleaned !== DEFAULT_DISPLAY_NAME ? `, ${cleaned}` : ""
  if (!now) {
    return suffix ? `Welcome back${suffix}` : "Welcome to SignBridge"
  }
  const hour = now.getHours()
  if (hour < 12) return `Good Morning${suffix}`
  if (hour < 17) return `Good Afternoon${suffix}`
  return `Good Evening${suffix}`
}

export function getLocalDateKey(date: Date = new Date()): string {
  const y = date.getFullYear()
  const m = String(date.getMonth() + 1).padStart(2, "0")
  const d = String(date.getDate()).padStart(2, "0")
  return `${y}-${m}-${d}`
}

/** "Today, 4:05 PM", "Yesterday, 9:30 AM" or "Mar 3, 9:30 AM"; empty for an invalid date. */
export function formatSessionTimestamp(iso: string, now: Date = new Date()): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return ""
  const todayKey = getLocalDateKey(now)
  const yesterday = new Date(now)
  yesterday.setDate(now.getDate() - 1)
  const yesterdayKey = getLocalDateKey(yesterday)
  const targetKey = getLocalDateKey(date)

  const timeStr = date.toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit"
  })

  if (targetKey === todayKey) return `Today, ${timeStr}`
  if (targetKey === yesterdayKey) return `Yesterday, ${timeStr}`
  return `${date.toLocaleDateString([], { month: "short", day: "numeric" })}, ${timeStr}`
}
