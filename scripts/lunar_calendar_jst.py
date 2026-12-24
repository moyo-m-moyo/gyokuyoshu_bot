"""Modern Japanese fixed-qi (現代定気法) lunisolar calendar & sai-ji event mapper in JST.

Computes for every JST date:
- active_season (four-ri boundaries: 立春 / 立夏 / 立秋 / 立冬)
- lunar_year, lunar_month, lunar_day, is_leap_month (and month length for 晦日)
- solar_term (24 solar term name if occurring on that JST date, else None)
- active_events (deduplicated sorted list of event IDs matching spec_02_to_05_design.md)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

from astronomy_jst import (
    SolarTermEvent,
    get_new_moons_in_range,
    get_year_solar_terms,
    is_rat_day,
)

FOUR_SEASON_TERMS: dict[str, str] = {
    "立春": "spring",
    "立夏": "summer",
    "立秋": "autumn",
    "立冬": "winter",
}


@dataclass(frozen=True)
class LunarMonthInfo:
    """A single synodic lunar month in JST."""

    start_date: dt.date
    end_date: dt.date
    length: int
    lunar_year: int
    lunar_month: int
    is_leap_month: bool
    has_principal_term: bool


@dataclass(frozen=True)
class CalendarDayRecord:
    """One JST calendar day entry for the bot calendar table."""

    jst_date: str
    active_season: str
    lunar_year: int
    lunar_month: int
    lunar_day: int
    is_leap_month: bool
    solar_term: str | None
    active_events: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "jst_date": self.jst_date,
            "active_season": self.active_season,
            "lunar_year": self.lunar_year,
            "lunar_month": self.lunar_month,
            "lunar_day": self.lunar_day,
            "is_leap_month": self.is_leap_month,
            "solar_term": self.solar_term,
            "active_events": list(self.active_events),
        }


def _find_first_rat_day(start: dt.date, end: dt.date) -> dt.date:
    cur = start
    while cur <= end:
        if is_rat_day(cur):
            return cur
        cur += dt.timedelta(days=1)
    raise RuntimeError(f"No Rat day found in range {start}..{end}")


def _build_lunar_months(
    start_year: int,
    end_year: int,
    solar_terms_by_year: dict[int, list[SolarTermEvent]],
) -> list[LunarMonthInfo]:
    """Build labeled synodic lunar months covering [start_year, end_year] inclusive."""
    pad_start = start_year - 2
    pad_end = end_year + 2

    new_moons = get_new_moons_in_range(
        dt.date(pad_start, 1, 1),
        dt.date(pad_end, 12, 31),
    )
    if len(new_moons) < 24:
        raise RuntimeError("Insufficient new moon events computed for lunar calendar")

    # Collect all principal solar term (中気) JST dates
    principal_dates: set[dt.date] = set()
    winter_solstices: dict[int, dt.date] = {}
    for y in range(pad_start, pad_end + 1):
        for term in solar_terms_by_year[y]:
            if term.is_principal:
                principal_dates.add(term.jst_date)
            if term.longitude_deg == 270:
                winter_solstices[y] = term.jst_date

    # Raw synodic month intervals [start_date, end_date]
    raw_months: list[tuple[dt.date, dt.date, int, bool]] = []
    for i in range(len(new_moons) - 1):
        s_date = new_moons[i].jst_date
        e_date = new_moons[i + 1].jst_date - dt.timedelta(days=1)
        length = (e_date - s_date).days + 1
        if length not in (29, 30):
            raise RuntimeError(f"Unexpected lunar month length {length} for {s_date}..{e_date}")
        has_principal = any(
            s_date + dt.timedelta(days=offset) in principal_dates for offset in range(length)
        )
        raw_months.append((s_date, e_date, length, has_principal))

    def find_month_index(target_date: dt.date) -> int:
        for idx, (s_date, e_date, _, _) in enumerate(raw_months):
            if s_date <= target_date <= e_date:
                return idx
        raise RuntimeError(f"Date {target_date} not covered by computed synodic months")

    ws_indices: dict[int, int] = {}
    for y in range(start_year - 1, end_year + 2):
        ws_indices[y] = find_month_index(winter_solstices[y])

    labeled: dict[int, LunarMonthInfo] = {}
    for y in range(start_year - 1, end_year + 1):
        idx0 = ws_indices[y]
        idx1 = ws_indices[y + 1]
        count = idx1 - idx0
        if count not in (12, 13):
            raise RuntimeError(
                f"Expected 12 or 13 lunar months between winter solstices {y} and {y + 1}, got {count}"
            )

        leap_idx: int | None = None
        if count == 13:
            # First month after Month 11 (idx0) and before next Month 11 (idx1) without a 中気
            for cand in range(idx0 + 1, idx1):
                if not raw_months[cand][3]:
                    leap_idx = cand
                    break
            if leap_idx is None:
                raise RuntimeError(f"No principal-term-free leap month found in cycle {y}..{y + 1}")

        cur_year = y
        cur_month = 11
        for m_idx in range(idx0, idx1):
            s_date, e_date, length, has_principal = raw_months[m_idx]
            if m_idx == idx0:
                info = LunarMonthInfo(
                    start_date=s_date,
                    end_date=e_date,
                    length=length,
                    lunar_year=cur_year,
                    lunar_month=11,
                    is_leap_month=False,
                    has_principal_term=has_principal,
                )
            elif m_idx == leap_idx:
                info = LunarMonthInfo(
                    start_date=s_date,
                    end_date=e_date,
                    length=length,
                    lunar_year=cur_year,
                    lunar_month=cur_month,
                    is_leap_month=True,
                    has_principal_term=has_principal,
                )
            else:
                if cur_month == 12:
                    cur_month = 1
                    cur_year += 1
                else:
                    cur_month += 1
                info = LunarMonthInfo(
                    start_date=s_date,
                    end_date=e_date,
                    length=length,
                    lunar_year=cur_year,
                    lunar_month=cur_month,
                    is_leap_month=False,
                    has_principal_term=has_principal,
                )
            labeled[m_idx] = info

    return [labeled[idx] for idx in sorted(labeled)]


def _compute_active_season(
    d: dt.date,
    season_boundaries: dict[int, tuple[dt.date, dt.date, dt.date, dt.date]],
) -> str:
    risshun, rikka, risshu, ritto = season_boundaries[d.year]
    if d < risshun:
        return "winter"
    if d < rikka:
        return "spring"
    if d < risshu:
        return "summer"
    if d < ritto:
        return "autumn"
    return "winter"


def _compute_active_events(
    d: dt.date,
    solar_term: str | None,
    lunar_month: int,
    lunar_day: int,
    lunar_month_length: int,
    is_leap_month: bool,
    gregorian_nenohi_dates: set[dt.date],
    lunar_nenohi_dates: set[dt.date],
) -> tuple[str, ...]:
    events: set[str] = set()

    # 1. Solar term events (二十四節気)
    if solar_term == "立春":
        events.add("risshun")
    elif solar_term == "立秋":
        events.add("risshu")

    # 2. Gregorian side of gregorian_and_lunar events
    m, day = d.month, d.day
    if m == 1 and day == 1:
        events.add("ganjitsu")
    if d in gregorian_nenohi_dates:
        events.add("nenohi")
    if m == 1 and day == 7:
        events.add("wakana")
    if m == 3 and day == 31:
        events.add("sangatsujin")
    if m == 4 and day == 1:
        events.add("koromogae")
    if m == 5 and day == 5:
        events.add("tango")
    if m == 6 and day == 30:
        events.add("natsubarae")
    if m == 7 and day == 7:
        events.add("tanabata")
    if m == 9 and day == 9:
        events.add("choyo")
    if m == 9 and day == 30:
        events.add("kugatsujin")
    if m == 12 and 20 <= day <= 30:
        events.add("seibo")
    if m == 12 and day == 31:
        events.add("joya")

    # 3. Lunar side (non-leap months only)
    if not is_leap_month:
        if lunar_month == 1 and lunar_day == 1:
            events.add("ganjitsu")
        if d in lunar_nenohi_dates:
            events.add("nenohi")
        if lunar_month == 1 and lunar_day == 7:
            events.add("wakana")
        if lunar_month == 3 and lunar_day == lunar_month_length:
            events.add("sangatsujin")
        if lunar_month == 4 and lunar_day == 1:
            events.add("koromogae")
        if lunar_month == 5 and lunar_day == 5:
            events.add("tango")
        if lunar_month == 6 and lunar_day == lunar_month_length:
            events.add("natsubarae")
        if lunar_month == 7 and lunar_day == 7:
            events.add("tanabata")
        if lunar_month == 8 and lunar_day == 15:
            events.add("jugoya")
        if lunar_month == 9 and lunar_day == 9:
            events.add("choyo")
        if lunar_month == 9 and lunar_day == 13:
            events.add("jusanya")
        if lunar_month == 9 and lunar_day == lunar_month_length:
            events.add("kugatsujin")
        if lunar_month == 12 and 20 <= lunar_day <= lunar_month_length - 1:
            events.add("seibo")
        if lunar_month == 12 and lunar_day == lunar_month_length:
            events.add("joya")

    return tuple(sorted(events))


def build_jst_calendar(start_year: int = 2026, end_year: int = 2050) -> list[CalendarDayRecord]:
    """Generate deterministic JST calendar records for [start_year-01-01, end_year-12-31]."""
    if start_year > end_year:
        raise ValueError(f"start_year ({start_year}) must be <= end_year ({end_year})")
    if start_year < 1990 or end_year > 2100:
        raise ValueError(f"Supported year range is 1990..2100, got {start_year}..{end_year}")

    solar_terms_by_year: dict[int, list[SolarTermEvent]] = {
        y: get_year_solar_terms(y) for y in range(start_year - 2, end_year + 3)
    }

    solar_term_by_date: dict[dt.date, str] = {}
    season_boundaries: dict[int, tuple[dt.date, dt.date, dt.date, dt.date]] = {}
    for y in range(start_year, end_year + 1):
        by_name: dict[str, dt.date] = {}
        for term in solar_terms_by_year[y]:
            if term.jst_date in solar_term_by_date:
                raise RuntimeError(f"Duplicate solar term on date {term.jst_date}")
            solar_term_by_date[term.jst_date] = term.name
            by_name[term.name] = term.jst_date
        season_boundaries[y] = (
            by_name["立春"],
            by_name["立夏"],
            by_name["立秋"],
            by_name["立冬"],
        )

    lunar_months = _build_lunar_months(start_year, end_year, solar_terms_by_year)

    # Index lunar months by date and precompute lunar nenohi (first Rat day of non-leap Month 1)
    lunar_by_date: dict[dt.date, tuple[LunarMonthInfo, int]] = {}
    lunar_nenohi_dates: set[dt.date] = set()
    for lm in lunar_months:
        if lm.lunar_month == 1 and not lm.is_leap_month:
            lunar_nenohi_dates.add(_find_first_rat_day(lm.start_date, lm.end_date))
        for offset in range(lm.length):
            d = lm.start_date + dt.timedelta(days=offset)
            lunar_by_date[d] = (lm, offset + 1)

    # Precompute Gregorian nenohi (first Rat day of Gregorian January)
    gregorian_nenohi_dates: set[dt.date] = {
        _find_first_rat_day(dt.date(y, 1, 1), dt.date(y, 1, 31))
        for y in range(start_year, end_year + 1)
    }

    start_date = dt.date(start_year, 1, 1)
    end_date = dt.date(end_year, 12, 31)
    total_days = (end_date - start_date).days + 1

    records: list[CalendarDayRecord] = []
    for i in range(total_days):
        d = start_date + dt.timedelta(days=i)
        if d not in lunar_by_date:
            raise RuntimeError(f"Missing lunar mapping for JST date {d}")
        lm, lunar_day = lunar_by_date[d]
        solar_term = solar_term_by_date.get(d)
        active_season = _compute_active_season(d, season_boundaries)
        active_events = _compute_active_events(
            d=d,
            solar_term=solar_term,
            lunar_month=lm.lunar_month,
            lunar_day=lunar_day,
            lunar_month_length=lm.length,
            is_leap_month=lm.is_leap_month,
            gregorian_nenohi_dates=gregorian_nenohi_dates,
            lunar_nenohi_dates=lunar_nenohi_dates,
        )
        records.append(
            CalendarDayRecord(
                jst_date=d.isoformat(),
                active_season=active_season,
                lunar_year=lm.lunar_year,
                lunar_month=lm.lunar_month,
                lunar_day=lunar_day,
                is_leap_month=lm.is_leap_month,
                solar_term=solar_term,
                active_events=active_events,
            )
        )

    return records
