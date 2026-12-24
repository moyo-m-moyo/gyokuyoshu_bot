#!/usr/bin/env python3
"""Generate 25-year JST calendar table (2026-01-01 to 2050-12-31).

Writes deterministic JSON to data/jst_calendar_2026_2050.json using only the
Python 3 standard library.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lunar_calendar_jst import CalendarDayRecord, build_jst_calendar  # noqa: E402

DEFAULT_START_YEAR = 2026
DEFAULT_END_YEAR = 2050
DEFAULT_OUTPUT = REPO_ROOT / "data" / "jst_calendar_2026_2050.json"
DEFAULT_SCHEMA = REPO_ROOT / "data" / "tag_schema.json"


def load_allowed_event_ids(schema_path: Path = DEFAULT_SCHEMA) -> set[str]:
    """Load canonical EventId enum from data/tag_schema.json."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    enum_values = data["$defs"]["EventId"]["enum"]
    if not isinstance(enum_values, list) or not enum_values:
        raise ValueError("Invalid EventId enum in tag_schema.json")
    return set(enum_values)


def validate_calendar_records(
    records: list[CalendarDayRecord],
    allowed_events: set[str],
    expected_days: int | None = None,
) -> None:
    """Validate structural invariants of generated calendar records."""
    if expected_days is not None and len(records) != expected_days:
        raise ValueError(f"Expected {expected_days} calendar days, got {len(records)}")

    seen_dates: set[str] = set()
    valid_seasons = {"spring", "summer", "autumn", "winter"}
    for rec in records:
        if rec.jst_date in seen_dates:
            raise ValueError(f"Duplicate jst_date: {rec.jst_date}")
        seen_dates.add(rec.jst_date)
        if rec.active_season not in valid_seasons:
            raise ValueError(f"Invalid active_season {rec.active_season!r} on {rec.jst_date}")
        if not (1 <= rec.lunar_month <= 12):
            raise ValueError(f"Invalid lunar_month {rec.lunar_month} on {rec.jst_date}")
        if not (1 <= rec.lunar_day <= 30):
            raise ValueError(f"Invalid lunar_day {rec.lunar_day} on {rec.jst_date}")
        events_list = list(rec.active_events)
        if events_list != sorted(set(events_list)):
            raise ValueError(f"active_events must be deduplicated & sorted on {rec.jst_date}")
        unknown = set(events_list) - allowed_events
        if unknown:
            raise ValueError(f"Unknown event IDs {unknown} on {rec.jst_date}")


def write_calendar_json(
    records: list[CalendarDayRecord],
    output_path: Path,
) -> Path:
    """Serialize calendar records deterministically to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [rec.to_dict() for rec in records]
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic JST calendar table (2026-2050)."
    )
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    allowed_events = load_allowed_event_ids(args.schema)
    records = build_jst_calendar(start_year=args.start_year, end_year=args.end_year)
    expected_days = 9131 if (args.start_year == 2026 and args.end_year == 2050) else None
    validate_calendar_records(records, allowed_events=allowed_events, expected_days=expected_days)
    write_calendar_json(records, args.output)
    print(
        f"Generated {len(records)} JST calendar days "
        f"({records[0].jst_date} .. {records[-1].jst_date}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
