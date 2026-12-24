#!/usr/bin/env python3
"""Read-only corpus loader with Nichibunken volume correction and author resolution."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nichibunken_parser import (  # noqa: E402
    DEFAULT_CACHE_PATH,
    NichibunkenDataset,
    NichibunkenParseError,
    load_nichibunken_dataset,
)
from thread_audit_models import (  # noqa: E402
    DEFAULT_NIJL_PATH,
    DEFAULT_OVERRIDES_PATH,
    EXCLUDED_VOLUME,
    EXPECTED_HONKA_COUNT,
    NB_SECTION_TO_NIJL_VOL_CAT,
    NOTES_TEXT_KEY,
    PoemRecord,
    ThreadAuditError,
)


def extract_notes_text(notes_value: Any) -> str:
    """Extract normalized left-note text from NIJL `notes` field."""
    if notes_value is None:
        return ""
    if isinstance(notes_value, dict):
        raw_val = notes_value.get(NOTES_TEXT_KEY)
        if raw_val is None:
            parts: list[str] = []
            for value in notes_value.values():
                if isinstance(value, list):
                    parts.extend(str(item) for item in value if item)
                elif value:
                    parts.append(str(value))
            return " ".join(parts).strip()
        if isinstance(raw_val, list):
            return " ".join(str(item) for item in raw_val if item).strip()
        return str(raw_val).strip()
    if isinstance(notes_value, list):
        return " ".join(str(item) for item in notes_value if item).strip()
    return str(notes_value).strip()


def load_keep_empty_author_numbers(overrides_path: Path) -> frozenset[int]:
    """Load explicit empty-author poem numbers from `cleansing_overrides.json`."""
    if not overrides_path.exists() or not overrides_path.is_file():
        raise ThreadAuditError(
            f"オーバーライド定義ファイルが見つかりません: {overrides_path}"
        )
    try:
        data = json.loads(overrides_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ThreadAuditError(
            f"オーバーライド定義JSONの読み込みに失敗しました ({overrides_path}): {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ThreadAuditError(
            f"オーバーライド定義JSONのルートはdict想定ですが {type(data).__name__} でした"
        )

    keep_items = data.get("author_empty_keep_explicit")
    if not isinstance(keep_items, list):
        raise ThreadAuditError(
            "オーバーライド定義に `author_empty_keep_explicit` リストがありません"
        )

    keep_numbers: set[int] = set()
    for idx, item in enumerate(keep_items):
        if not isinstance(item, dict) or not isinstance(item.get("number"), int):
            raise ThreadAuditError(
                f"`author_empty_keep_explicit[{idx}]` の形式が不正です"
            )
        keep_numbers.add(int(item["number"]))
    return frozenset(keep_numbers)


def build_honka_records(
    raw_records: Sequence[dict[str, Any]],
    nb_dataset: NichibunkenDataset | None,
    keep_empty_authors: frozenset[int],
    expected_count: int | None = EXPECTED_HONKA_COUNT,
) -> tuple[PoemRecord, ...]:
    """Filter honka poems, apply volume boundary corrections, and resolve authors."""
    honka_raw: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_records):
        if not isinstance(item, dict) or not isinstance(item.get("number"), int):
            raise ThreadAuditError(
                f"NIJL JSONのインデックス {idx} に不正なレコードがあります"
            )
        if item.get("volume") == EXCLUDED_VOLUME:
            continue
        honka_raw.append(item)

    honka_raw.sort(key=lambda r: int(r["number"]))

    if expected_count is not None and len(honka_raw) != expected_count:
        raise ThreadAuditError(
            f"本編歌数が想定と一致しません: expected={expected_count}, actual={len(honka_raw)}"
        )

    records: list[PoemRecord] = []
    last_non_empty_author = ""

    for item in honka_raw:
        number = int(item["number"])
        raw_volume = str(item.get("volume") or "").strip()
        raw_category = str(item.get("category") or "").strip()
        raw_author = str(item.get("author") or "").strip()
        kotobagaki = str(item.get("kotobagaki") or "").strip()
        waka_display = str(item.get("waka_display") or "").strip()
        notes_text = extract_notes_text(item.get("notes"))
        has_notes = bool(notes_text)

        # Apply Nichibunken/Iwanami volume boundary correction (巻一〜巻二十 only).
        corr_volume = raw_volume
        corr_category = raw_category
        if nb_dataset is not None:
            nb_entry = nb_dataset.by_alt_number.get(number) or nb_dataset.by_number.get(
                number
            )
            if nb_entry is not None and nb_entry.section_title in NB_SECTION_TO_NIJL_VOL_CAT:
                corr_volume, corr_category = NB_SECTION_TO_NIJL_VOL_CAT[
                    nb_entry.section_title
                ]
        volume_corrected = (corr_volume != raw_volume) or (
            corr_category != raw_category
        )

        # Resolve empty authors per spec_01_cleansing.md Section 5.
        author_inherited = False
        if raw_author:
            resolved_author = raw_author
            last_non_empty_author = raw_author
        elif has_notes or number in keep_empty_authors:
            resolved_author = ""
        else:
            resolved_author = last_non_empty_author
            author_inherited = bool(resolved_author)

        records.append(
            PoemRecord(
                number=number,
                raw_volume=raw_volume,
                raw_category=raw_category,
                volume=corr_volume,
                category=corr_category,
                volume_corrected=volume_corrected,
                raw_author=raw_author,
                author=resolved_author,
                author_inherited=author_inherited,
                kotobagaki=kotobagaki,
                waka_display=waka_display,
                notes_text=notes_text,
                has_notes=has_notes,
            )
        )

    return tuple(records)


def load_honka_corpus(
    nijl_path: Path = DEFAULT_NIJL_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
    nb_cache_path: Path = DEFAULT_CACHE_PATH,
    expected_count: int | None = EXPECTED_HONKA_COUNT,
) -> tuple[PoemRecord, ...]:
    """Load the read-only Gyokuyoshu honka dataset with corrected volumes & authors."""
    if not nijl_path.exists() or not nijl_path.is_file():
        raise ThreadAuditError(f"NIJL JSONファイルが見つかりません: {nijl_path}")
    try:
        raw_data = json.loads(nijl_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ThreadAuditError(
            f"NIJL JSONの読み込みに失敗しました ({nijl_path}): {exc}"
        ) from exc

    if not isinstance(raw_data, list):
        raise ThreadAuditError(
            f"NIJL JSONのルート要素はlist想定ですが {type(raw_data).__name__} でした"
        )

    keep_empty = load_keep_empty_author_numbers(overrides_path)

    try:
        nb_dataset = load_nichibunken_dataset(
            cache_path=nb_cache_path, allow_fetch=False
        )
    except NichibunkenParseError as exc:
        raise ThreadAuditError(
            f"巻境界補正用の日文研キャッシュ読み込みに失敗しました: {exc}"
        ) from exc

    return build_honka_records(
        raw_records=raw_data,
        nb_dataset=nb_dataset,
        keep_empty_authors=keep_empty,
        expected_count=expected_count,
    )
