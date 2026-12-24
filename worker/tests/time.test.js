import assert from "node:assert/strict";
import test from "node:test";
import { getJstDateTime, getTimeSlot } from "../src/time.js";

test("getTimeSlot maps every JST hour 0..23 according to Spec #2", () => {
  const expected = {
    0: "night",
    1: "night",
    2: "night",
    3: "night",
    4: "dawn",
    5: "dawn",
    6: "dawn",
    7: "morning",
    8: "morning",
    9: "morning",
    10: "morning",
    11: "day",
    12: "day",
    13: "day",
    14: "day",
    15: "day",
    16: "evening",
    17: "evening",
    18: "evening",
    19: "night",
    20: "night",
    21: "night",
    22: "night",
    23: "night",
  };
  for (let h = 0; h < 24; h += 1) {
    assert.equal(getTimeSlot(h), expected[h], `hour ${h}`);
  }
});

test("getTimeSlot rejects out-of-range or non-integer hours", () => {
  assert.throws(() => getTimeSlot(-1), RangeError);
  assert.throws(() => getTimeSlot(24), RangeError);
  assert.throws(() => getTimeSlot(12.5), RangeError);
});

test("getJstDateTime converts UTC timestamps across JST midnight boundary", () => {
  // 2026-02-03T15:00:00Z === 2026-02-04T00:00:00+09:00
  const midnightJst = getJstDateTime(new Date("2026-02-03T15:00:00Z"));
  assert.deepEqual(midnightJst, {
    jstDate: "2026-02-04",
    jstHour: 0,
    timeSlot: "night",
  });

  // 2026-02-03T14:59:59Z === 2026-02-03T23:59:59+09:00
  const beforeMidnight = getJstDateTime(new Date("2026-02-03T14:59:59Z"));
  assert.deepEqual(beforeMidnight, {
    jstDate: "2026-02-03",
    jstHour: 23,
    timeSlot: "night",
  });

  // 2026-02-03T19:00:00Z === 2026-02-04T04:00:00+09:00 (dawn)
  const dawnJst = getJstDateTime(Date.parse("2026-02-03T19:00:00Z"));
  assert.deepEqual(dawnJst, {
    jstDate: "2026-02-04",
    jstHour: 4,
    timeSlot: "dawn",
  });

  // 2026-12-31T15:00:00Z === 2027-01-01T00:00:00+09:00 (year rollover)
  const newYearJst = getJstDateTime(new Date("2026-12-31T15:00:00Z"));
  assert.deepEqual(newYearJst, {
    jstDate: "2027-01-01",
    jstHour: 0,
    timeSlot: "night",
  });
});

test("getJstDateTime rejects invalid date input", () => {
  assert.throws(() => getJstDateTime(new Date("invalid")), RangeError);
});
