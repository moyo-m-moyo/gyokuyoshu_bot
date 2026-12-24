#!/usr/bin/env python3
"""Deterministically build Cloudflare D1 seed SQL files from canonical JSON datasets.

Generates:
- worker/migrations/0002_seed_poems.sql  (poems, poem_seasons, poem_time_slots, poem_events)
- worker/migrations/0003_seed_calendar.sql  (calendar_days)

Uses INSERT OR REPLACE for idempotency and omits BEGIN/COMMIT statements for
Cloudflare D1 remote --file compatibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POEMS_JSON = REPO_ROOT / "data" / "gyokuyoshu_clean.json"
DEFAULT_TAGS_JSON = REPO_ROOT / "data" / "poem_tags.json"
DEFAULT_CALENDAR_JSON = REPO_ROOT / "data" / "jst_calendar_2026_2050.json"
DEFAULT_OUT_DIR = REPO_ROOT / "worker" / "migrations"


def sql_literal(value: Any) -> str:
    """Format a Python scalar as a SQLite SQL literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    raise TypeError(f"Unsupported SQL literal type: {type(value).__name__}")


def render_batched_inserts(
    table: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    batch_size: int = 50,
) -> list[str]:
    """Render multi-row INSERT OR REPLACE statements without transaction wrappers."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    col_sql = ", ".join(columns)
    statements: list[str] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        value_lines = [
            "  (" + ", ".join(sql_literal(v) for v in row) + ")" for row in chunk
        ]
        stmt = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES\n" + ",\n".join(value_lines) + ";"
        statements.append(stmt)
    return statements


def load_json_array(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSON array file."""
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    return data


def build_poems_seed_sql(
    poems: list[dict[str, Any]],
    tags: list[dict[str, Any]],
    poem_batch_size: int = 25,
    tag_batch_size: int = 100,
) -> str:
    """Build deterministic 0002_seed_poems.sql content."""
    sorted_poems = sorted(poems, key=lambda p: int(p["number"]))
    sorted_tags = sorted(tags, key=lambda t: int(t["number"]))

    selectable_numbers = {int(p["number"]) for p in sorted_poems if p["is_selectable"]}
    tag_numbers = {int(t["number"]) for t in sorted_tags}
    if selectable_numbers != tag_numbers:
        missing = sorted(selectable_numbers - tag_numbers)[:5]
        extra = sorted(tag_numbers - selectable_numbers)[:5]
        raise ValueError(
            f"Selectable poems and tag numbers mismatch: missing={missing}, extra={extra}"
        )

    # Order poems so reply targets (is_selectable == 0) exist if FK checks are enabled,
    # or insert all with NULL reply_number? Even cleaner: insert replies first or parent after reply,
    # wait: every reply has number == parent.number + 1 (or any number), so inserting non-selectable
    # poems first and selectable poems second guarantees FK reply_number always points to an existing row!
    poems_ordered_for_fk = sorted(
        sorted_poems,
        key=lambda p: (1 if p["is_selectable"] else 0, int(p["number"])),
    )

    poem_rows: list[tuple[Any, ...]] = []
    for p in poems_ordered_for_fk:
        children = p.get("reply_children") or []
        if len(children) > 1:
            raise ValueError(f"Poem #{p['number']} has multiple reply_children: {children}")
        reply_number = int(children[0]) if children else None
        poem_rows.append(
            (
                int(p["number"]),
                str(p["number_raw"]),
                str(p["volume"]),
                str(p["category"]),
                str(p["author"]),
                str(p["kotobagaki"]),
                str(p["waka_display"]),
                p["notes_text"] if p["notes_text"] is not None else None,
                reply_number,
                1 if p["is_selectable"] else 0,
                str(p["source_url"]),
            )
        )

    season_rows: list[tuple[int, str]] = []
    time_slot_rows: list[tuple[int, str]] = []
    event_rows: list[tuple[int, str]] = []
    for t in sorted_tags:
        num = int(t["number"])
        for season in t["seasons"]:
            season_rows.append((num, str(season)))
        for slot in t["time_slots"]:
            time_slot_rows.append((num, str(slot)))
        for ev in t["events"]:
            event_rows.append((num, str(ev)))

    parts: list[str] = [
        "-- Gyokuyoshu Bluesky Bot - Poems & Semantic Tags Seed (0002_seed_poems.sql)",
        "-- Generated deterministically by scripts/build_d1_seed.py.",
        "-- Note: No BEGIN TRANSACTION / COMMIT for Cloudflare D1 remote --file compatibility.",
        "",
    ]
    parts.extend(
        render_batched_inserts(
            "poems",
            (
                "number",
                "number_raw",
                "volume",
                "category",
                "author",
                "kotobagaki",
                "waka_display",
                "notes_text",
                "reply_number",
                "is_selectable",
                "source_url",
            ),
            poem_rows,
            batch_size=poem_batch_size,
        )
    )
    parts.append("")
    parts.extend(
        render_batched_inserts(
            "poem_seasons",
            ("poem_number", "season"),
            season_rows,
            batch_size=tag_batch_size,
        )
    )
    parts.append("")
    parts.extend(
        render_batched_inserts(
            "poem_time_slots",
            ("poem_number", "time_slot"),
            time_slot_rows,
            batch_size=tag_batch_size,
        )
    )
    parts.append("")
    parts.extend(
        render_batched_inserts(
            "poem_events",
            ("poem_number", "event_id"),
            event_rows,
            batch_size=tag_batch_size,
        )
    )
    return "\n".join(parts) + "\n"


def build_calendar_seed_sql(
    calendar_days: list[dict[str, Any]],
    batch_size: int = 100,
) -> str:
    """Build deterministic 0003_seed_calendar.sql content."""
    sorted_days = sorted(calendar_days, key=lambda d: str(d["jst_date"]))
    cal_rows: list[tuple[Any, ...]] = []
    for day in sorted_days:
        events_json = json.dumps(day["active_events"], ensure_ascii=False, separators=(",", ":"))
        cal_rows.append(
            (
                str(day["jst_date"]),
                str(day["active_season"]),
                events_json,
                int(day["lunar_year"]),
                int(day["lunar_month"]),
                int(day["lunar_day"]),
                1 if day["is_leap_month"] else 0,
                day["solar_term"] if day["solar_term"] is not None else None,
            )
        )

    parts: list[str] = [
        "-- Gyokuyoshu Bluesky Bot - 25-Year JST Calendar Seed (0003_seed_calendar.sql)",
        "-- Generated deterministically by scripts/build_d1_seed.py.",
        "-- Note: No BEGIN TRANSACTION / COMMIT for Cloudflare D1 remote --file compatibility.",
        "",
    ]
    parts.extend(
        render_batched_inserts(
            "calendar_days",
            (
                "jst_date",
                "active_season",
                "active_events_json",
                "lunar_year",
                "lunar_month",
                "lunar_day",
                "is_leap_month",
                "solar_term",
            ),
            cal_rows,
            batch_size=batch_size,
        )
    )
    return "\n".join(parts) + "\n"


def generate_seed_files(
    poems_path: Path = DEFAULT_POEMS_JSON,
    tags_path: Path = DEFAULT_TAGS_JSON,
    calendar_path: Path = DEFAULT_CALENDAR_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    """Generate both D1 seed SQL files and return their paths."""
    poems = load_json_array(poems_path)
    tags = load_json_array(tags_path)
    calendar_days = load_json_array(calendar_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    poems_sql_path = out_dir / "0002_seed_poems.sql"
    calendar_sql_path = out_dir / "0003_seed_calendar.sql"

    poems_sql_path.write_text(build_poems_seed_sql(poems, tags), encoding="utf-8")
    calendar_sql_path.write_text(build_calendar_seed_sql(calendar_days), encoding="utf-8")
    return poems_sql_path, calendar_sql_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic D1 seed SQL files.")
    parser.add_argument("--poems", type=Path, default=DEFAULT_POEMS_JSON)
    parser.add_argument("--tags", type=Path, default=DEFAULT_TAGS_JSON)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    poems_sql, calendar_sql = generate_seed_files(
        poems_path=args.poems,
        tags_path=args.tags,
        calendar_path=args.calendar,
        out_dir=args.out_dir,
    )
    print(f"Wrote {poems_sql} ({poems_sql.stat().st_size:,} bytes)")
    print(f"Wrote {calendar_sql} ({calendar_sql.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
