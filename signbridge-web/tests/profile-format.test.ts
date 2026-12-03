import { describe, test } from "node:test"
import assert from "node:assert/strict"

import {
  createFreshUserId,
  DEFAULT_DISPLAY_NAME,
  formatSessionTimestamp,
  getDisplayInitials,
  getLocalDateKey,
  getTimeGreetingForName
} from "../lib/profile-format.ts"

describe("createFreshUserId", () => {
  test("creates short, prefixed, unique ids", () => {
    const ids = new Set(Array.from({ length: 50 }, () => createFreshUserId()))
    assert.equal(ids.size, 50)
    for (const id of ids) {
      assert.match(id, /^sb_[a-z0-9]{6,21}$/)
    }
  })
})

describe("getDisplayInitials", () => {
  test("uses the first letter of the first two words", () => {
    assert.equal(getDisplayInitials("ada lovelace byron"), "AL")
  })

  test("uses the first two letters of a single name", () => {
    assert.equal(getDisplayInitials("  maya "), "MA")
  })

  test("falls back to SB for a missing or default name", () => {
    assert.equal(getDisplayInitials(), "SB")
    assert.equal(getDisplayInitials("   "), "SB")
    assert.equal(getDisplayInitials(DEFAULT_DISPLAY_NAME), "SB")
  })
})

describe("getTimeGreetingForName", () => {
  const at = (hour: number) => new Date(2026, 0, 15, hour, 30)

  test("greets by time of day", () => {
    assert.equal(getTimeGreetingForName("Maya", at(8)), "Good Morning, Maya")
    assert.equal(getTimeGreetingForName("Maya", at(12)), "Good Afternoon, Maya")
    assert.equal(getTimeGreetingForName("Maya", at(17)), "Good Evening, Maya")
  })

  test("leaves the name out when it is the default", () => {
    assert.equal(getTimeGreetingForName(DEFAULT_DISPLAY_NAME, at(9)), "Good Morning")
  })

  test("uses a neutral greeting when there is no local clock (server render)", () => {
    assert.equal(getTimeGreetingForName("Maya", null), "Welcome back, Maya")
    assert.equal(getTimeGreetingForName("", null), "Welcome to SignBridge")
  })
})

describe("getLocalDateKey", () => {
  test("zero-pads month and day", () => {
    assert.equal(getLocalDateKey(new Date(2026, 2, 5)), "2026-03-05")
  })
})

describe("formatSessionTimestamp", () => {
  const now = new Date(2026, 5, 10, 18, 0)

  test("labels sessions from today and yesterday", () => {
    assert.match(formatSessionTimestamp(new Date(2026, 5, 10, 9, 5).toISOString(), now), /^Today, /)
    assert.match(formatSessionTimestamp(new Date(2026, 5, 9, 23, 59).toISOString(), now), /^Yesterday, /)
  })

  test("shows the date for older sessions", () => {
    const out = formatSessionTimestamp(new Date(2026, 5, 1, 9, 5).toISOString(), now)
    assert.doesNotMatch(out, /^(Today|Yesterday)/)
    assert.match(out, /1/)
  })

  test("handles a month boundary for yesterday", () => {
    const firstOfMonth = new Date(2026, 6, 1, 8, 0)
    assert.match(formatSessionTimestamp(new Date(2026, 5, 30, 20, 0).toISOString(), firstOfMonth), /^Yesterday, /)
  })

  test("returns an empty string for an invalid date", () => {
    assert.equal(formatSessionTimestamp("not-a-date", now), "")
  })
})
