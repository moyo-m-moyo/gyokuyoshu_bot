#!/usr/bin/env python3
"""Shared schema configuration, corpus loader, and data models for Phase 2 tagging.

Provides read-only loading and integrity validation for `data/tag_schema.json`
and `data/gyokuyoshu_clean.json` using only the Python 3 standard library.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ROOT_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DEFAULT_CLEAN_DATASET_PATH: Final[Path] = ROOT_DIR / "data" / "gyokuyoshu_clean.json"
DEFAULT_TAG_SCHEMA_PATH: Final[Path] = ROOT_DIR / "data" / "tag_schema.json"
DEFAULT_CHUNKS_DIR: Final[Path] = ROOT_DIR / "data" / "tagging_chunks"


class TaggingDataError(Exception):
    """Raised when schema or dataset files are missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class TagSchemaConfig:
    """Validated runtime configuration loaded from `data/tag_schema.json`."""

    schema_version: str
    expected_total_poems: int
    expected_selectable_units: int
    expected_reply_poems: int
    default_chunk_size: int
    expected_chunk_count: int
    any_season: str
    specific_seasons: frozenset[str]
    allowed_seasons: frozenset[str]
    any_time_slot: str
    specific_time_slots: frozenset[str]
    allowed_time_slots: frozenset[str]
    excessive_slot_warning_threshold: int
    allowed_events: frozenset[str]
    seasonal_category_requirements: dict[str, str]
    strong_time_keywords: dict[str, tuple[str, ...]]
    required_fields: frozenset[str]
    allowed_fields: frozenset[str]


@dataclass(frozen=True)
class CleanPoem:
    """Normalized read-only poem record from `data/gyokuyoshu_clean.json`."""

    number: int
    volume: str
    category: str
    author: str
    kotobagaki: str
    waka_display: str
    notes_text: str | None
    thread_id: str | None
    thread_role: str | None
    reply_to: int | None
    reply_children: tuple[int, ...]
    is_selectable: bool


@dataclass(frozen=True)
class CleanCorpus:
    """Indexed view of `data/gyokuyoshu_clean.json` for tagging and linting."""

    poems_by_number: dict[int, CleanPoem]
    selectable_numbers: tuple[int, ...]
    selectable_set: frozenset[int]
    non_selectable_set: frozenset[int]

    def get_unit_poems(self, number: int) -> tuple[CleanPoem, ...]:
        """Return the parent poem followed by any linked reply child poems."""
        poem = self.poems_by_number.get(number)
        if poem is None:
            raise KeyError(f"Poem number {number} not found in corpus")
        unit: list[CleanPoem] = [poem]
        for child_num in poem.reply_children:
            child = self.poems_by_number.get(child_num)
            if child is not None:
                unit.append(child)
        return tuple(unit)

    def get_unit_evidence_texts(self, number: int) -> tuple[str, ...]:
        """Return all non-empty kotobagaki, waka_display, and notes_text in the unit."""
        texts: list[str] = []
        for poem in self.get_unit_poems(number):
            if poem.kotobagaki:
                texts.append(poem.kotobagaki)
            if poem.waka_display:
                texts.append(poem.waka_display)
            if poem.notes_text:
                texts.append(poem.notes_text)
        return tuple(texts)

    def get_unit_time_texts(self, number: int) -> tuple[str, ...]:
        """Return all non-empty kotobagaki and waka_display texts in the unit."""
        texts: list[str] = []
        for poem in self.get_unit_poems(number):
            if poem.kotobagaki:
                texts.append(poem.kotobagaki)
            if poem.waka_display:
                texts.append(poem.waka_display)
        return tuple(texts)


def is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def load_json_file(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file with structured error reporting."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise TaggingDataError(f"ファイルが見つかりません: {path}") from exc
    except OSError as exc:
        raise TaggingDataError(f"ファイルを読み込めません: {path} ({exc})") from exc

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise TaggingDataError(
            f"JSON の解析に失敗しました: {path} (line {exc.lineno}, col {exc.colno}: {exc.msg})"
        ) from exc


def _require_str_list(obj: Any, field_name: str, source: Path) -> tuple[str, ...]:
    if not isinstance(obj, list) or not all(isinstance(item, str) and item for item in obj):
        raise TaggingDataError(
            f"スキーマ定義 `{field_name}` は非空文字列の配列である必要があります: {source}"
        )
    return tuple(obj)


def load_tag_schema(path: Path = DEFAULT_TAG_SCHEMA_PATH) -> TagSchemaConfig:
    """Load and validate `data/tag_schema.json` into a `TagSchemaConfig`."""
    raw = load_json_file(path)
    if not isinstance(raw, dict):
        raise TaggingDataError(f"スキーマのルートは JSON オブジェクトである必要があります: {path}")

    defs = raw.get("$defs")
    meta = raw.get("x-gyokuyoshu")
    if not isinstance(defs, dict) or not isinstance(meta, dict):
        raise TaggingDataError(f"`$defs` または `x-gyokuyoshu` が欠落しています: {path}")

    tag_record = defs.get("TagRecord")
    if not isinstance(tag_record, dict):
        raise TaggingDataError(f"`$defs.TagRecord` が定義されていません: {path}")

    required_fields = frozenset(
        _require_str_list(tag_record.get("required"), "$defs.TagRecord.required", path)
    )
    properties = tag_record.get("properties")
    if not isinstance(properties, dict) or not properties:
        raise TaggingDataError(f"`$defs.TagRecord.properties` が不正です: {path}")
    allowed_fields = frozenset(str(k) for k in properties.keys())

    seasons_meta = meta.get("seasons")
    time_meta = meta.get("time_slots")
    events_meta = meta.get("events")
    dataset_exp = meta.get("dataset_expectations")
    seasonal_req = meta.get("seasonal_category_requirements")
    strong_kw_raw = meta.get("strong_time_keywords")

    if not all(
        isinstance(section, dict)
        for section in (
            seasons_meta,
            time_meta,
            events_meta,
            dataset_exp,
            seasonal_req,
            strong_kw_raw,
        )
    ):
        raise TaggingDataError(f"`x-gyokuyoshu` 内の必須セクションが不足または不正です: {path}")

    any_season = seasons_meta.get("any_value")
    if not isinstance(any_season, str) or not any_season:
        raise TaggingDataError(f"`seasons.any_value` が不正です: {path}")
    specific_seasons = frozenset(
        _require_str_list(seasons_meta.get("specific_values"), "x-gyokuyoshu.seasons.specific_values", path)
    )

    any_time_slot = time_meta.get("any_value")
    if not isinstance(any_time_slot, str) or not any_time_slot:
        raise TaggingDataError(f"`time_slots.any_value` が不正です: {path}")
    specific_time_slots = frozenset(
        _require_str_list(
            time_meta.get("specific_values"), "x-gyokuyoshu.time_slots.specific_values", path
        )
    )

    excessive_threshold = time_meta.get("excessive_slot_warning_threshold")
    if not is_strict_int(excessive_threshold) or excessive_threshold < 2:
        raise TaggingDataError(
            f"`time_slots.excessive_slot_warning_threshold` は2以上の整数である必要があります: {path}"
        )

    allowed_events = frozenset(str(k) for k in events_meta.keys())
    if not allowed_events:
        raise TaggingDataError(f"`x-gyokuyoshu.events` が空です: {path}")

    # Cross-check `$defs` enums against `x-gyokuyoshu` metadata
    def_seasons = frozenset(
        _require_str_list(
            defs.get("SpecificSeason", {}).get("enum"), "$defs.SpecificSeason.enum", path
        )
    )
    def_time_slots = frozenset(
        _require_str_list(
            defs.get("SpecificTimeSlot", {}).get("enum"), "$defs.SpecificTimeSlot.enum", path
        )
    )
    def_events = frozenset(
        _require_str_list(defs.get("EventId", {}).get("enum"), "$defs.EventId.enum", path)
    )
    if def_seasons != specific_seasons:
        raise TaggingDataError(f"`$defs.SpecificSeason.enum` と `x-gyokuyoshu.seasons` が不一致です: {path}")
    if def_time_slots != specific_time_slots:
        raise TaggingDataError(
            f"`$defs.SpecificTimeSlot.enum` と `x-gyokuyoshu.time_slots` が不一致です: {path}"
        )
    if def_events != allowed_events:
        raise TaggingDataError(f"`$defs.EventId.enum` と `x-gyokuyoshu.events` が不一致です: {path}")

    seasonal_category_requirements: dict[str, str] = {}
    for cat, req_season in seasonal_req.items():
        if not isinstance(cat, str) or not isinstance(req_season, str) or req_season not in specific_seasons:
            raise TaggingDataError(
                f"`seasonal_category_requirements` の値が不正です ({cat!r}: {req_season!r}): {path}"
            )
        seasonal_category_requirements[cat] = req_season

    strong_time_keywords: dict[str, tuple[str, ...]] = {}
    for slot, keywords in strong_kw_raw.items():
        if not isinstance(slot, str) or slot not in specific_time_slots:
            raise TaggingDataError(
                f"`strong_time_keywords` に未定義のスロットがあります ({slot!r}): {path}"
            )
        strong_time_keywords[slot] = _require_str_list(
            keywords, f"x-gyokuyoshu.strong_time_keywords.{slot}", path
        )

    expected_fields = (
        "total_poems",
        "selectable_units",
        "reply_poems",
        "default_chunk_size",
        "expected_chunk_count",
    )
    for key in expected_fields:
        val = dataset_exp.get(key)
        if not is_strict_int(val) or val <= 0:
            raise TaggingDataError(f"`dataset_expectations.{key}` は正の整数である必要があります: {path}")

    schema_version = meta.get("schema_version")
    if not isinstance(schema_version, str) or not schema_version:
        raise TaggingDataError(f"`x-gyokuyoshu.schema_version` が不正です: {path}")

    return TagSchemaConfig(
        schema_version=schema_version,
        expected_total_poems=dataset_exp["total_poems"],
        expected_selectable_units=dataset_exp["selectable_units"],
        expected_reply_poems=dataset_exp["reply_poems"],
        default_chunk_size=dataset_exp["default_chunk_size"],
        expected_chunk_count=dataset_exp["expected_chunk_count"],
        any_season=any_season,
        specific_seasons=specific_seasons,
        allowed_seasons=specific_seasons | {any_season},
        any_time_slot=any_time_slot,
        specific_time_slots=specific_time_slots,
        allowed_time_slots=specific_time_slots | {any_time_slot},
        excessive_slot_warning_threshold=excessive_threshold,
        allowed_events=allowed_events,
        seasonal_category_requirements=seasonal_category_requirements,
        strong_time_keywords=strong_time_keywords,
        required_fields=required_fields,
        allowed_fields=allowed_fields,
    )


def load_clean_corpus(path: Path = DEFAULT_CLEAN_DATASET_PATH) -> CleanCorpus:
    """Load and index `data/gyokuyoshu_clean.json` into a `CleanCorpus`."""
    raw = load_json_file(path)
    if not isinstance(raw, list) or not raw:
        raise TaggingDataError(f"コーパス JSON は非空の配列である必要があります: {path}")

    poems_by_number: dict[int, CleanPoem] = {}
    selectable_list: list[int] = []
    non_selectable_list: list[int] = []

    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TaggingDataError(f"レコード[{idx}]が JSON オブジェクトではありません: {path}")
        number = item.get("number")
        if not is_strict_int(number) or number <= 0:
            raise TaggingDataError(f"レコード[{idx}]の `number` が不正です ({number!r}): {path}")
        if number in poems_by_number:
            raise TaggingDataError(f"コーパス内で歌番号 #{number} が重複しています: {path}")

        is_selectable = item.get("is_selectable")
        if not isinstance(is_selectable, bool):
            raise TaggingDataError(
                f"歌番号 #{number} の `is_selectable` が真偽値ではありません: {path}"
            )

        reply_children_raw = item.get("reply_children", [])
        if not isinstance(reply_children_raw, list) or not all(
            is_strict_int(child) for child in reply_children_raw
        ):
            raise TaggingDataError(
                f"歌番号 #{number} の `reply_children` が整数配列ではありません: {path}"
            )

        reply_to = item.get("reply_to")
        if reply_to is not None and not is_strict_int(reply_to):
            raise TaggingDataError(f"歌番号 #{number} の `reply_to` が不正です: {path}")

        notes_text = item.get("notes_text")
        if notes_text is not None and not isinstance(notes_text, str):
            raise TaggingDataError(f"歌番号 #{number} の `notes_text` が不正です: {path}")

        poem = CleanPoem(
            number=number,
            volume=str(item.get("volume") or ""),
            category=str(item.get("category") or ""),
            author=str(item.get("author") or ""),
            kotobagaki=str(item.get("kotobagaki") or ""),
            waka_display=str(item.get("waka_display") or ""),
            notes_text=notes_text,
            thread_id=str(item["thread_id"]) if item.get("thread_id") is not None else None,
            thread_role=str(item["thread_role"]) if item.get("thread_role") is not None else None,
            reply_to=reply_to,
            reply_children=tuple(reply_children_raw),
            is_selectable=is_selectable,
        )
        poems_by_number[number] = poem
        if is_selectable:
            selectable_list.append(number)
        else:
            non_selectable_list.append(number)

    # Verify thread links reference existing poems
    for poem in poems_by_number.values():
        for child_num in poem.reply_children:
            if child_num not in poems_by_number:
                raise TaggingDataError(
                    f"歌番号 #{poem.number} の `reply_children` に存在しない歌番号 #{child_num} が含まれています: {path}"
                )
        if poem.reply_to is not None and poem.reply_to not in poems_by_number:
            raise TaggingDataError(
                f"歌番号 #{poem.number} の `reply_to` に存在しない歌番号 #{poem.reply_to} が指定されています: {path}"
            )

    selectable_sorted = tuple(sorted(selectable_list))
    return CleanCorpus(
        poems_by_number=poems_by_number,
        selectable_numbers=selectable_sorted,
        selectable_set=frozenset(selectable_sorted),
        non_selectable_set=frozenset(non_selectable_list),
    )
