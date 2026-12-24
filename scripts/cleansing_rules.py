#!/usr/bin/env python3
"""Deterministic cleansing rules, data models, and loaders for Gyokuyoshu master data.

This module uses only the Python 3 standard library and operates strictly without
depending on `data/reference/` (which is `.gitignore`d). All static correction
definitions come from repository-tracked JSON files:
- `data/cleansing_overrides.json`
- `data/volume_boundaries.json`
- `data/threads.json`
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

EXCLUDED_VOLUME: Final[str] = "（別巻）"
NOTES_TEXT_KEY: Final[str] = "左注原表記"
EXPECTED_HONKA_COUNT: Final[int] = 2800
EXPECTED_VOLUME_BOUNDARY_COUNT: Final[int] = 19
EXPECTED_THREAD_COUNT: Final[int] = 68
EXPECTED_NOTES_COUNT: Final[int] = 29
EXPECTED_EMPTY_AUTHOR_KEEP_COUNT: Final[int] = 33
EXPECTED_AUTHOR_INHERITED_COUNT: Final[int] = 71
EXPECTED_SELECTABLE_COUNT: Final[int] = 2732
BLUESKY_MAX_CHARS: Final[int] = 300

DEFAULT_NIJL_PATH: Final[Path] = Path("data/gyokuyoshu.json")
DEFAULT_OVERRIDES_PATH: Final[Path] = Path("data/cleansing_overrides.json")
DEFAULT_VOLUME_BOUNDARIES_PATH: Final[Path] = Path("data/volume_boundaries.json")
DEFAULT_THREADS_PATH: Final[Path] = Path("data/threads.json")
DEFAULT_CLEAN_OUTPUT_PATH: Final[Path] = Path("data/gyokuyoshu_clean.json")
DEFAULT_REPORT_PATH: Final[Path] = (
    Path.home() / "agy_gyokuyoshu_clean_build_report.md"
)

# Variant-note (`＊`) patterns
RE_ASTERISK_PAREN_NOTE: Final[re.Pattern[str]] = re.compile(r"（＊[^）]*）")
RE_ASTERISK_SLASH_TAIL_NOTE: Final[re.Pattern[str]] = re.compile(
    r"／\s*＊[0-9０-９][^＊\s／]*イ(?=／)"
)
RE_ASTERISK_TAIL_NOTE: Final[re.Pattern[str]] = re.compile(
    r"\s*＊[0-9０-９][^＊\s／]*イ"
)

# Whitespace normalization (collapse consecutive horizontal spaces)
RE_MULTI_SPACE: Final[re.Pattern[str]] = re.compile(r"[ \t]{2,}")

# Character classes for two-character odoriji (`＋＋`) expansion
RE_KANJI: Final[re.Pattern[str]] = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶ]"
)
RE_HIRAGANA: Final[re.Pattern[str]] = re.compile(r"[\u3041-\u3096]")

FORBIDDEN_CLEAN_CHARS: Final[tuple[str, ...]] = ("■", "＊", "＋")


class CleansingError(Exception):
    """Raised when input validation, cleansing rules, or assertions fail."""


@dataclass(frozen=True)
class GaijiRule:
    """Single missing-glyph (`■`) replacement rule verified against Iwanami."""

    number: int
    field: str
    before: str
    after: str
    source: str


@dataclass(frozen=True)
class OdorijiOverride:
    """Explicit override rule for a non-standard `＋＋` occurrence."""

    number: int
    field: str
    before: str
    after: str
    reason: str = ""


@dataclass(frozen=True)
class CleansingOverrides:
    """Structured contents of `data/cleansing_overrides.json`."""

    schema_version: str
    verified_date: str
    gaiji_rules: tuple[GaijiRule, ...]
    kotobagaki_odoriji_overrides: tuple[OdorijiOverride, ...]
    waka_odoriji_overrides: tuple[OdorijiOverride, ...]
    author_empty_keep_explicit: frozenset[int]
    author_empty_inherit_c_confirmed: frozenset[int]

    def gaiji_for(self, number: int, field: str) -> tuple[GaijiRule, ...]:
        return tuple(
            r for r in self.gaiji_rules if r.number == number and r.field == field
        )

    def odoriji_for(self, number: int, field: str) -> tuple[OdorijiOverride, ...]:
        source = (
            self.waka_odoriji_overrides
            if field == "waka_display"
            else self.kotobagaki_odoriji_overrides
            if field == "kotobagaki"
            else ()
        )
        return tuple(ov for ov in source if ov.number == number)


@dataclass(frozen=True)
class VolumeBoundaryCorrection:
    """Single static volume/category correction entry for a boundary poem."""

    number: int
    before_volume: str
    before_category: str
    volume: str
    category: str


@dataclass(frozen=True)
class ThreadDefinition:
    """Static definition of one confirmed Category 1 exchange thread."""

    thread_id: str
    root: int
    replies: tuple[int, ...]
    poems: tuple[int, ...]
    volume: str
    category: str
    match_rules: tuple[str, ...]
    raw_volume_boundary_crossed: bool


@dataclass(frozen=True)
class ChangeRecord:
    """Tracked before/after diff for audit reporting."""

    category: str  # "volume_boundary", "asterisk", "gaiji", "odoriji", "author"
    number: int
    field: str
    before: str
    after: str
    detail: str = ""


@dataclass(frozen=True)
class CleanPoemRecord:
    """Cleansed and enriched master record for one Gyokuyoshu honka poem."""

    id: str
    number: int
    number_raw: str
    volume: str
    category: str
    volume_corrected: bool
    author: str
    author_inherited: bool
    kotobagaki: str
    waka_display: str
    notes_text: str | None
    source_url: str
    thread_id: str | None
    thread_role: str | None
    reply_to: int | None
    reply_children: tuple[int, ...]
    is_selectable: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dict."""
        return {
            "id": self.id,
            "number": self.number,
            "number_raw": self.number_raw,
            "volume": self.volume,
            "category": self.category,
            "volume_corrected": self.volume_corrected,
            "author": self.author,
            "author_inherited": self.author_inherited,
            "kotobagaki": self.kotobagaki,
            "waka_display": self.waka_display,
            "notes_text": self.notes_text,
            "source_url": self.source_url,
            "thread_id": self.thread_id,
            "thread_role": self.thread_role,
            "reply_to": self.reply_to,
            "reply_children": list(self.reply_children),
            "is_selectable": self.is_selectable,
        }


# ---------------------------------------------------------------------------
# JSON Loaders (strict read-only validation)
# ---------------------------------------------------------------------------


def _read_json_file(path: Path, label: str) -> Any:
    if not path.exists():
        raise CleansingError(f"{label}が見つかりません: {path}")
    if not path.is_file():
        raise CleansingError(f"{label}が通常ファイルではありません: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CleansingError(f"{label}の読み込みに失敗しました ({path}): {exc}") from exc
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CleansingError(f"{label}のJSON解析に失敗しました ({path}): {exc}") from exc


def load_raw_nijl_records(path: Path = DEFAULT_NIJL_PATH) -> list[dict[str, Any]]:
    """Load `data/gyokuyoshu.json` in read-only mode and validate record shapes."""
    parsed = _read_json_file(path, "NIJL元データJSON")
    if not isinstance(parsed, list):
        raise CleansingError(
            f"NIJL元データJSONのルートはlist想定ですが {type(parsed).__name__} でした"
        )
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise CleansingError(
                f"NIJL元データ[{idx}]がdictではありません: {type(item).__name__}"
            )
        if not isinstance(item.get("number"), int):
            raise CleansingError(
                f"NIJL元データ[{idx}]に整数型の 'number' がありません"
            )
        records.append(item)
    return records


def load_cleansing_overrides(
    path: Path = DEFAULT_OVERRIDES_PATH,
) -> CleansingOverrides:
    """Load and validate `data/cleansing_overrides.json`."""
    data = _read_json_file(path, "オーバーライド辞書JSON")
    if not isinstance(data, dict):
        raise CleansingError(
            f"オーバーライド辞書のルートはdict想定ですが {type(data).__name__} でした"
        )

    gaiji_raw = data.get("gaiji_replacements")
    koto_od_raw = data.get("kotobagaki_odoriji_overrides")
    waka_od_raw = data.get("waka_odoriji_3char_exceptions")
    keep_raw = data.get("author_empty_keep_explicit")
    inherit_c_raw = data.get("author_empty_inherit_c_confirmed")

    for key_name, val in (
        ("gaiji_replacements", gaiji_raw),
        ("kotobagaki_odoriji_overrides", koto_od_raw),
        ("waka_odoriji_3char_exceptions", waka_od_raw),
        ("author_empty_keep_explicit", keep_raw),
        ("author_empty_inherit_c_confirmed", inherit_c_raw),
    ):
        if not isinstance(val, list):
            raise CleansingError(f"オーバーライド辞書に '{key_name}' リストがありません")

    gaiji_rules: list[GaijiRule] = []
    for idx, entry in enumerate(gaiji_raw):
        if not isinstance(entry, dict):
            raise CleansingError(f"gaiji_replacements[{idx}] がdictではありません")
        num = entry.get("number")
        field = entry.get("field")
        before = entry.get("before")
        after = entry.get("after")
        if (
            not isinstance(num, int)
            or not isinstance(field, str)
            or not isinstance(before, str)
            or not isinstance(after, str)
        ):
            raise CleansingError(f"gaiji_replacements[{idx}] の必須項目が不正です")
        gaiji_rules.append(
            GaijiRule(
                number=num,
                field=field,
                before=before,
                after=after,
                source=str(entry.get("source") or ""),
            )
        )

    koto_overrides: list[OdorijiOverride] = []
    for idx, entry in enumerate(koto_od_raw):
        if not isinstance(entry, dict):
            raise CleansingError(
                f"kotobagaki_odoriji_overrides[{idx}] がdictではありません"
            )
        num = entry.get("number")
        before = entry.get("before")
        after = entry.get("after")
        if not isinstance(num, int) or not isinstance(before, str) or not isinstance(after, str):
            raise CleansingError(
                f"kotobagaki_odoriji_overrides[{idx}] の必須項目が不正です"
            )
        koto_overrides.append(
            OdorijiOverride(
                number=num,
                field="kotobagaki",
                before=before,
                after=after,
                reason=str(entry.get("reason") or ""),
            )
        )

    waka_overrides: list[OdorijiOverride] = []
    for idx, entry in enumerate(waka_od_raw):
        if not isinstance(entry, dict):
            raise CleansingError(
                f"waka_odoriji_3char_exceptions[{idx}] がdictではありません"
            )
        num = entry.get("number")
        before = entry.get("before")
        after = entry.get("after")
        if not isinstance(num, int) or not isinstance(before, str) or not isinstance(after, str):
            raise CleansingError(
                f"waka_odoriji_3char_exceptions[{idx}] の必須項目が不正です"
            )
        waka_overrides.append(
            OdorijiOverride(
                number=num,
                field="waka_display",
                before=before,
                after=after,
                reason=str(entry.get("reason") or "3文字反復例外"),
            )
        )

    keep_numbers: set[int] = set()
    for idx, entry in enumerate(keep_raw):
        if not isinstance(entry, dict) or not isinstance(entry.get("number"), int):
            raise CleansingError(f"author_empty_keep_explicit[{idx}] が不正です")
        keep_numbers.add(int(entry["number"]))

    inherit_c_numbers: set[int] = set()
    for idx, num in enumerate(inherit_c_raw):
        if not isinstance(num, int):
            raise CleansingError(
                f"author_empty_inherit_c_confirmed[{idx}] が整数ではありません"
            )
        inherit_c_numbers.add(num)

    return CleansingOverrides(
        schema_version=str(data.get("schema_version") or ""),
        verified_date=str(data.get("verified_date") or ""),
        gaiji_rules=tuple(gaiji_rules),
        kotobagaki_odoriji_overrides=tuple(koto_overrides),
        waka_odoriji_overrides=tuple(waka_overrides),
        author_empty_keep_explicit=frozenset(keep_numbers),
        author_empty_inherit_c_confirmed=frozenset(inherit_c_numbers),
    )


def load_volume_boundaries(
    path: Path = DEFAULT_VOLUME_BOUNDARIES_PATH,
) -> dict[int, VolumeBoundaryCorrection]:
    """Load and validate static volume boundary corrections."""
    data = _read_json_file(path, "巻・部立境界補正定義JSON")
    if not isinstance(data, dict):
        raise CleansingError(
            f"巻・部立境界補正定義のルートはdict想定ですが {type(data).__name__} でした"
        )
    items = data.get("corrections")
    if not isinstance(items, list):
        raise CleansingError("巻・部立境界補正定義に 'corrections' リストがありません")

    mapping: dict[int, VolumeBoundaryCorrection] = {}
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise CleansingError(f"corrections[{idx}] がdictではありません")
        num = entry.get("number")
        before_vol = entry.get("before_volume")
        before_cat = entry.get("before_category")
        vol = entry.get("volume")
        cat = entry.get("category")
        if (
            not isinstance(num, int)
            or not isinstance(before_vol, str)
            or not isinstance(before_cat, str)
            or not isinstance(vol, str)
            or not isinstance(cat, str)
        ):
            raise CleansingError(f"corrections[{idx}] の必須項目が不正です")
        if num in mapping:
            raise CleansingError(f"巻境界補正の歌番号が重複しています: #{num}")
        mapping[num] = VolumeBoundaryCorrection(
            number=num,
            before_volume=before_vol,
            before_category=before_cat,
            volume=vol,
            category=cat,
        )
    return mapping


def load_threads_config(
    path: Path = DEFAULT_THREADS_PATH,
) -> tuple[ThreadDefinition, ...]:
    """Load and validate static Category 1 exchange thread definitions."""
    data = _read_json_file(path, "贈答歌スレッド定義JSON")
    if not isinstance(data, dict):
        raise CleansingError(
            f"贈答歌スレッド定義のルートはdict想定ですが {type(data).__name__} でした"
        )
    items = data.get("threads")
    if not isinstance(items, list):
        raise CleansingError("贈答歌スレッド定義に 'threads' リストがありません")

    threads: list[ThreadDefinition] = []
    seen_ids: set[str] = set()
    seen_poems: set[int] = set()

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise CleansingError(f"threads[{idx}] がdictではありません")
        tid = entry.get("thread_id")
        root = entry.get("root")
        replies = entry.get("replies")
        poems = entry.get("poems")
        volume = entry.get("volume")
        category = entry.get("category")
        match_rules = entry.get("match_rules", [])
        raw_cross = entry.get("raw_volume_boundary_crossed", False)

        if (
            not isinstance(tid, str)
            or not tid
            or not isinstance(root, int)
            or not isinstance(replies, list)
            or not all(isinstance(r, int) for r in replies)
            or not replies
            or not isinstance(poems, list)
            or not all(isinstance(p, int) for p in poems)
            or not isinstance(volume, str)
            or not isinstance(category, str)
            or not isinstance(match_rules, list)
            or not isinstance(raw_cross, bool)
        ):
            raise CleansingError(f"threads[{idx}] の項目型または構造が不正です")

        expected_poems = [root, *replies]
        if poems != expected_poems:
            raise CleansingError(
                f"threads[{idx}] ({tid}): poems={poems} が [root, *replies]={expected_poems} と一致しません"
            )
        if tid in seen_ids:
            raise CleansingError(f"スレッドIDが重複しています: {tid}")
        seen_ids.add(tid)

        for p_num in poems:
            if p_num in seen_poems:
                raise CleansingError(
                    f"歌番号 #{p_num} が複数スレッドに重複所属しています ({tid})"
                )
            seen_poems.add(p_num)

        threads.append(
            ThreadDefinition(
                thread_id=tid,
                root=root,
                replies=tuple(replies),
                poems=tuple(poems),
                volume=volume,
                category=category,
                match_rules=tuple(str(r) for r in match_rules),
                raw_volume_boundary_crossed=raw_cross,
            )
        )

    return tuple(threads)


# ---------------------------------------------------------------------------
# Pure Cleansing Functions
# ---------------------------------------------------------------------------


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive horizontal spaces and trim leading/trailing whitespace."""
    return RE_MULTI_SPACE.sub(" ", text).strip()


def extract_raw_notes_text(notes_value: Any) -> str | None:
    """Extract plain left-note text from raw NIJL `notes` dict/value, or None."""
    if notes_value is None:
        return None
    if isinstance(notes_value, dict):
        raw_val = notes_value.get(NOTES_TEXT_KEY)
        if raw_val is None:
            parts: list[str] = []
            for value in notes_value.values():
                if isinstance(value, list):
                    parts.extend(str(item) for item in value if item)
                elif value:
                    parts.append(str(value))
            text = " ".join(parts)
        elif isinstance(raw_val, list):
            text = " ".join(str(item) for item in raw_val if item)
        else:
            text = str(raw_val)
    elif isinstance(notes_value, list):
        text = " ".join(str(item) for item in notes_value if item)
    else:
        text = str(notes_value)

    normalized = normalize_whitespace(text)
    return normalized if normalized else None


def strip_variant_notes(text: str) -> str:
    """Remove all `＊` variant annotations (parenthetical, tail, and inline markers).

    Handles:
    - Bracketed notes: `（＊…）` (including `#89` `イニナシ`, `#401`, `#2622`, `#2741`)
    - Slash-bounded tail notes inside quoted waka (`#2195`: `／＊２頼むみきはのイ／` -> `／`)
    - Tail notes (`＊[0-9０-９]…イ`, including multiple notes on `#153` and `#2622`)
    - Remaining inline position markers (`＊`)
    - Whitespace normalization after stripping
    """
    if "＊" not in text:
        return normalize_whitespace(text)

    cleaned = RE_ASTERISK_PAREN_NOTE.sub("", text)
    cleaned = RE_ASTERISK_SLASH_TAIL_NOTE.sub("", cleaned)
    cleaned = RE_ASTERISK_TAIL_NOTE.sub("", cleaned)
    cleaned = cleaned.replace("＊", "")
    cleaned = normalize_whitespace(cleaned)

    if "＊" in cleaned:
        raise CleansingError(f"校異注記除去後に '＊' が残存しています: {cleaned!r}")
    return cleaned


def apply_gaiji_replacements(
    text: str,
    number: int,
    field: str,
    rules: Sequence[GaijiRule],
) -> str:
    """Apply verified missing-glyph (`■`) replacements and assert none remain."""
    result = text
    for rule in rules:
        if rule.before not in result:
            raise CleansingError(
                f"欠字補完ルールが一致しません (#{number} {field}): "
                f"before={rule.before!r} not in {result!r}"
            )
        result = result.replace(rule.before, rule.after)

    if "■" in result:
        raise CleansingError(
            f"未定義の欠字 '■' が残存しています (#{number} {field}): {result!r}"
        )
    return result


def expand_odoriji(
    text: str,
    number: int,
    field: str,
    overrides: Sequence[OdorijiOverride] = (),
) -> str:
    """Expand all two-character odoriji (`＋＋`) deterministically per spec.

    Order of application:
    1. Explicit per-poem overrides from `cleansing_overrides.json`
       (3-4 char repeat exceptions and explicit kotobagaki overrides).
    2. Single kanji before `＋＋` -> `々` (e.g. `中＋＋` -> `中々`, `声＋＋` -> `声々`).
    3. Kanji + hiragana before `＋＋` -> repeat those 2 chars
       (e.g. `朝な＋＋` -> `朝な朝な`, `今や＋＋` -> `今や今や`).
    4. Pure hiragana 2 chars before `＋＋` -> repeat those 2 chars while preserving
       NIJL historical kana orthography.
    """
    result = text
    for ov in overrides:
        if ov.before not in result:
            raise CleansingError(
                f"踊り字オーバーライドが一致しません (#{number} {field}): "
                f"before={ov.before!r} not in {result!r}"
            )
        result = result.replace(ov.before, ov.after, 1)

    while "＋＋" in result:
        idx = result.index("＋＋")
        if idx >= 1 and RE_KANJI.match(result[idx - 1]):
            result = result[:idx] + "々" + result[idx + 2 :]
        elif (
            idx >= 2
            and RE_KANJI.match(result[idx - 2])
            and RE_HIRAGANA.match(result[idx - 1])
        ):
            unit = result[idx - 2 : idx]
            result = result[:idx] + unit + result[idx + 2 :]
        elif (
            idx >= 2
            and RE_HIRAGANA.match(result[idx - 2])
            and RE_HIRAGANA.match(result[idx - 1])
        ):
            unit = result[idx - 2 : idx]
            result = result[:idx] + unit + result[idx + 2 :]
        else:
            snippet = result[max(0, idx - 4) : idx + 6]
            raise CleansingError(
                f"機械展開できない '＋＋' パターンです (#{number} {field}): {snippet!r}"
            )

    if "＋" in result:
        raise CleansingError(
            f"踊り字展開後に '＋' が残存しています (#{number} {field}): {result!r}"
        )
    return result


def build_thread_lookup(
    threads: Sequence[ThreadDefinition],
) -> dict[int, tuple[str, str, int | None, tuple[int, ...], bool]]:
    """Build lookup mapping poem_number -> (thread_id, role, reply_to, reply_children, is_selectable)."""
    lookup: dict[int, tuple[str, str, int | None, tuple[int, ...], bool]] = {}
    for thread in threads:
        poems = thread.poems
        for pos, num in enumerate(poems):
            if num in lookup:
                raise CleansingError(
                    f"歌番号 #{num} が複数スレッドに重複しています ({thread.thread_id})"
                )
            role = "root" if pos == 0 else "reply"
            reply_to = None if pos == 0 else poems[pos - 1]
            reply_children = (poems[pos + 1],) if pos + 1 < len(poems) else ()
            is_selectable = pos == 0
            lookup[num] = (
                thread.thread_id,
                role,
                reply_to,
                reply_children,
                is_selectable,
            )
    return lookup


# ---------------------------------------------------------------------------
# Bluesky Formatting Helpers (for 300-character constraint verification)
# ---------------------------------------------------------------------------


def format_bluesky_post(record: CleanPoemRecord | Mapping[str, Any]) -> str:
    """Format a poem using the standard Bluesky post template.

    Template (matching `scripts/eda_gyokuyoshu.py`):
        {kotobagaki}\n{waka_display}\n— {author}（玉葉和歌集・{category}・{number}）
    Omits `kotobagaki` line if empty; omits `— {author}` prefix if `author` is empty.
    """
    if isinstance(record, CleanPoemRecord):
        kotobagaki = record.kotobagaki
        waka_display = record.waka_display
        author = record.author
        category = record.category
        number = record.number
    else:
        kotobagaki = str(record.get("kotobagaki") or "")
        waka_display = str(record.get("waka_display") or "")
        author = str(record.get("author") or "")
        category = str(record.get("category") or "")
        number = record.get("number")

    if author:
        footer = f"— {author}（玉葉和歌集・{category}・{number}）"
    else:
        footer = f"（玉葉和歌集・{category}・{number}）"

    if kotobagaki:
        return f"{kotobagaki}\n{waka_display}\n{footer}"
    return f"{waka_display}\n{footer}"


def format_bluesky_note_reply(notes_text: str) -> str:
    """Format a left-note reply post for Bluesky."""
    return f"【左注】{notes_text}"
