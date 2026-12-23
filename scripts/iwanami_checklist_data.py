#!/usr/bin/env python3
"""Data loading, alignment, volume correction, and target assembly for Iwanami checklist.

Reads `data/gyokuyoshu.json` (read-only) and `data/reference/nichibunken_waka_i016.html`
via `scripts/nichibunken_parser.py`, corrects NIJL's 19 volume-boundary 1-poem shifts
using Nichibunken alignment (`異同資料句番号`), computes each poem's position within its
corrected volume, and assembles full unabridged verification records for the 21 target
poems.

Uses only the Python 3 standard library.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nichibunken_parser import (  # noqa: E402
    DEFAULT_CACHE_PATH,
    NichibunkenDataset,
    NichibunkenEntry,
    NichibunkenParseError,
    SectionRange,
    load_nichibunken_dataset,
)

EXCLUDED_VOLUME: Final[str] = "（別巻）"
NOTES_TEXT_KEY: Final[str] = "左注原表記"
DEFAULT_NIJL_PATH: Final[Path] = Path("data/gyokuyoshu.json")

CATEGORY_MISSING_CHAR: Final[str] = "missing_char"
CATEGORY_EMPTY_AUTHOR_C: Final[str] = "empty_author_c"
CATEGORY_KOTOBAGAKI_ODORIJI: Final[str] = "kotobagaki_odoriji"

TARGET_TEXT_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("author", "作者"),
    ("kotobagaki", "詞書"),
    ("waka_display", "和歌本文"),
    ("notes", "左注"),
)

# Canonical mapping from Nichibunken short category names to full category names.
NB_CATEGORY_TO_FULL: Final[dict[str, str]] = {
    "春上": "春歌上",
    "春下": "春歌下",
    "夏": "夏歌",
    "秋上": "秋歌上",
    "秋下": "秋歌下",
    "冬": "冬歌",
    "賀": "賀歌",
    "旅": "旅歌",
    "恋一": "恋歌一",
    "恋二": "恋歌二",
    "恋三": "恋歌三",
    "恋四": "恋歌四",
    "恋五": "恋歌五",
    "雑一": "雑歌一",
    "雑二": "雑歌二",
    "雑三": "雑歌三",
    "雑四": "雑歌四",
    "雑五": "雑歌五",
    "釈教": "釈教歌",
    "神祇": "神祇歌",
}

# Explicit specification for the 2 kotobagaki `＋＋` poems requiring Iwanami verification.
DEFAULT_KOTOBAGAKI_ODORIJI_TARGETS: Final[tuple[tuple[int, str, str], ...]] = (
    (
        1516,
        "思ひいつ＋＋とかきて",
        "反復単位が2文字（「いつ」→「思ひいついつ」）か語全体（「思ひいつ思ひいつ」）か、岩波文庫の本文表記を確認する。",
    ),
    (
        2267,
        "おや＋＋なくをきゝて",
        "「おや＋＋」の展開形（「おやおやなく」か別の表記・語形か）を岩波文庫の本文で確認する。",
    ),
)

EXPECTED_MISSING_CHAR_NUMBERS: Final[tuple[int, ...]] = (
    16,
    150,
    401,
    730,
    954,
    1709,
    2663,
)
EXPECTED_EMPTY_AUTHOR_C_NUMBERS: Final[tuple[int, ...]] = (
    1104,
    1391,
    1587,
    2338,
    2350,
    2465,
    2489,
    2631,
    2635,
    2659,
    2660,
    2784,
)
EXPECTED_KOTOBAGAKI_ODORIJI_NUMBERS: Final[tuple[int, ...]] = (1516, 2267)
EXPECTED_ALL_TARGET_NUMBERS: Final[tuple[int, ...]] = tuple(
    sorted(
        EXPECTED_MISSING_CHAR_NUMBERS
        + EXPECTED_EMPTY_AUTHOR_C_NUMBERS
        + EXPECTED_KOTOBAGAKI_ODORIJI_NUMBERS
    )
)


class ChecklistGenerationError(Exception):
    """Raised when input validation, alignment, or checklist generation fails."""


@dataclass(frozen=True)
class CorrectedVolumePosition:
    """Volume/category assignment and within-volume position corrected via Nichibunken."""

    section_id: str
    volume_label: str  # e.g., "巻七"
    category_label: str  # e.g., "賀歌"
    display_name: str  # e.g., "巻七：賀歌"
    position_in_volume: int  # 1-indexed
    volume_total: int
    percent_approx: int  # integer rounded percentage
    boundary_tag: str  # "巻頭", "巻末", or ""
    nijl_volume: str
    nijl_category: str
    is_nijl_mismatch: bool

    def format_position_compact(self) -> str:
        """Format like `67首中 67首目・約100%・巻末` or `135首中 16首目・約12%`."""
        pct_part = (
            f"約{self.percent_approx}%・{self.boundary_tag}"
            if self.boundary_tag
            else f"約{self.percent_approx}%"
        )
        return f"{self.volume_total}首中 {self.position_in_volume}首目・{pct_part}"

    def format_position_long(self) -> str:
        """Format like `巻七：賀歌 — 67首中 67首目（約100%・巻末）`."""
        pct_part = (
            f"約{self.percent_approx}%・{self.boundary_tag}"
            if self.boundary_tag
            else f"約{self.percent_approx}%"
        )
        return (
            f"{self.display_name} — {self.volume_total}首中 "
            f"{self.position_in_volume}首目（{pct_part}）"
        )

    def format_mismatch_note(self) -> str | None:
        """Return an explicit annotation when NIJL metadata disagrees with Nichibunken."""
        if not self.is_nijl_mismatch:
            return None
        if self.boundary_tag == "巻末":
            pos_suffix = "末尾"
        elif self.boundary_tag == "巻頭":
            pos_suffix = "先頭"
        else:
            pos_suffix = f"（{self.volume_total}首中 {self.position_in_volume}首目）"
        return (
            f"※NIJL元メタデータでは「{self.nijl_category}」（{self.nijl_volume}）だが"
            f"岩波文庫・日文研では「{self.category_label}」（{self.volume_label}）{pos_suffix}"
        )


@dataclass(frozen=True)
class PoemFullRecord:
    """Complete unabridged poem record with corrected volume/position metadata."""

    number: int
    number_raw: str
    nijl_volume: str
    nijl_category: str
    author: str
    kotobagaki: str
    waka_display: str
    notes: str
    nb_number: int | None
    nb_author_name: str
    nb_author_code: str
    nb_waka_kana: str
    corrected_position: CorrectedVolumePosition


@dataclass(frozen=True)
class ChecklistItem:
    """Single target poem entry in the Iwanami Bunko verification checklist."""

    order_index: int  # 1..21
    category_key: str  # missing_char | empty_author_c | kotobagaki_odoriji
    category_label: str  # e.g., "■ 欠字（詞書）"
    summary_point: str  # Short summary for index table
    question_prompt: str  # Concrete verification question
    check_details: tuple[str, ...]  # Detailed bullet points under 確認ポイント
    high_alert: bool
    poem: PoemFullRecord
    prev_poem: PoemFullRecord | None
    next_poem: PoemFullRecord | None


@dataclass(frozen=True)
class ChecklistDataset:
    """Complete dataset required to render the Iwanami Bunko verification checklist."""

    nijl_path: Path
    nichibunken_path: Path
    total_honka: int
    aligned_honka: int
    volume_boundary_correction_count: int
    missing_char_poem_count: int
    missing_char_unique_pattern_count: int
    empty_author_c_count: int
    kotobagaki_odoriji_count: int
    items: tuple[ChecklistItem, ...]


def extract_notes_text(notes_value: Any) -> str:
    """Extract normalized plain text from a NIJL record's `notes` field."""
    if notes_value is None:
        return ""
    if isinstance(notes_value, str):
        return notes_value.strip()
    if isinstance(notes_value, dict):
        if NOTES_TEXT_KEY in notes_value:
            raw = notes_value[NOTES_TEXT_KEY]
            if isinstance(raw, list):
                return "\n".join(str(item) for item in raw).strip()
            return str(raw).strip()
        parts: list[str] = []
        for val in notes_value.values():
            if isinstance(val, list):
                parts.extend(str(item) for item in val)
            elif val is not None:
                parts.append(str(val))
        return "\n".join(parts).strip()
    if isinstance(notes_value, list):
        return "\n".join(str(item) for item in notes_value).strip()
    return str(notes_value).strip()


def load_nijl_honka(nijl_path: Path = DEFAULT_NIJL_PATH) -> list[dict[str, Any]]:
    """Load NIJL JSON read-only and return honka records sorted by poem number."""
    if not nijl_path.exists() or not nijl_path.is_file():
        raise ChecklistGenerationError(
            f"NIJL JSONファイルが見つかりません: {nijl_path}"
        )
    try:
        raw_text = nijl_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ChecklistGenerationError(
            f"NIJL JSONの読み込みに失敗しました ({nijl_path}): {exc}"
        ) from exc

    if not isinstance(parsed, list):
        raise ChecklistGenerationError(
            f"NIJL JSONのルート要素はlist想定ですが {type(parsed).__name__} でした"
        )

    honka: list[dict[str, Any]] = []
    seen_numbers: set[int] = set()
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict) or not isinstance(item.get("number"), int):
            raise ChecklistGenerationError(
                f"NIJL JSONのインデックス {idx} に不正なレコードがあります"
            )
        if item.get("volume") == EXCLUDED_VOLUME:
            continue
        num = int(item["number"])
        if num in seen_numbers:
            raise ChecklistGenerationError(
                f"NIJL本編データに重複した歌番号があります: #{num}"
            )
        seen_numbers.add(num)
        honka.append(item)

    if not honka:
        raise ChecklistGenerationError("NIJL本編レコードが0件です")

    honka.sort(key=lambda r: int(r["number"]))
    return honka


def parse_nb_section_title(section_title: str) -> tuple[str, str, str]:
    """Convert Nichibunken section title like `玉葉集　巻七：賀` into `(巻七, 賀歌, 巻七：賀歌)`."""
    cleaned = section_title.strip()
    if "　" in cleaned:
        _, remainder = cleaned.split("　", 1)
    elif " " in cleaned:
        _, remainder = cleaned.split(" ", 1)
    else:
        remainder = cleaned

    if "：" in remainder:
        vol_label, short_cat = remainder.split("：", 1)
    elif ":" in remainder:
        vol_label, short_cat = remainder.split(":", 1)
    else:
        return remainder.strip(), remainder.strip(), remainder.strip()

    vol_label = vol_label.strip()
    short_cat = short_cat.strip()
    full_cat = NB_CATEGORY_TO_FULL.get(short_cat)
    if full_cat is None:
        if short_cat.endswith("歌"):
            full_cat = short_cat
        elif len(short_cat) >= 2 and short_cat[-1] in "上下一二三四五":
            full_cat = f"{short_cat[:-1]}歌{short_cat[-1]}"
        else:
            full_cat = f"{short_cat}歌"
    return vol_label, full_cat, f"{vol_label}：{full_cat}"


def align_honka_to_nichibunken(
    honka: Sequence[Mapping[str, Any]],
    nb_dataset: NichibunkenDataset,
) -> dict[int, NichibunkenEntry]:
    """Align each NIJL honka poem to Nichibunken via `alt_number` (`異同資料句番号`) first."""
    aligned: dict[int, NichibunkenEntry] = {}
    for rec in honka:
        num = int(rec["number"])
        entry = nb_dataset.by_alt_number.get(num) or nb_dataset.by_number.get(num)
        if entry is None:
            raise ChecklistGenerationError(
                f"NIJL #{num} に対応する日文研エントリが見つかりません"
            )
        aligned[num] = entry
    return aligned


def compute_corrected_position(
    rec: Mapping[str, Any],
    nb_entry: NichibunkenEntry,
    section_ranges_by_id: Mapping[str, SectionRange],
) -> CorrectedVolumePosition:
    """Compute corrected volume/category and within-volume position for one poem."""
    sr = section_ranges_by_id.get(nb_entry.section_id)
    if sr is None:
        raise ChecklistGenerationError(
            f"日文研セクション範囲が見つかりません: {nb_entry.section_id!r} "
            f"(NIJL #{rec.get('number')})"
        )

    vol_label, full_cat, display_name = parse_nb_section_title(sr.section_title)
    pos = nb_entry.number - sr.start_number + 1
    total = sr.count
    if pos < 1 or pos > total:
        raise ChecklistGenerationError(
            f"巻内位置の算出結果が範囲外です: NIJL #{rec.get('number')} "
            f"(NB #{nb_entry.number}, range={sr.start_number}..{sr.end_number})"
        )

    pct = round(pos * 100 / total)
    if pos == 1:
        boundary_tag = "巻頭"
    elif pos == total:
        boundary_tag = "巻末"
    else:
        boundary_tag = ""

    nijl_vol = str(rec.get("volume") or "").strip()
    nijl_cat = str(rec.get("category") or "").strip()
    is_mismatch = (
        nb_entry.section_id != "i016-021" and nijl_cat != full_cat
    )

    return CorrectedVolumePosition(
        section_id=sr.section_id,
        volume_label=vol_label,
        category_label=full_cat,
        display_name=display_name,
        position_in_volume=pos,
        volume_total=total,
        percent_approx=pct,
        boundary_tag=boundary_tag,
        nijl_volume=nijl_vol,
        nijl_category=nijl_cat,
        is_nijl_mismatch=is_mismatch,
    )


def build_poem_full_record(
    rec: Mapping[str, Any],
    nb_entry: NichibunkenEntry,
    section_ranges_by_id: Mapping[str, SectionRange],
) -> PoemFullRecord:
    """Construct a complete unabridged `PoemFullRecord`."""
    pos = compute_corrected_position(rec, nb_entry, section_ranges_by_id)
    return PoemFullRecord(
        number=int(rec["number"]),
        number_raw=str(rec.get("number_raw") or f"{int(rec['number']):05d}"),
        nijl_volume=str(rec.get("volume") or ""),
        nijl_category=str(rec.get("category") or ""),
        author=str(rec.get("author") or ""),
        kotobagaki=str(rec.get("kotobagaki") or ""),
        waka_display=str(rec.get("waka_display") or ""),
        notes=extract_notes_text(rec.get("notes")),
        nb_number=nb_entry.number,
        nb_author_name=nb_entry.author_name,
        nb_author_code=nb_entry.author_code,
        nb_waka_kana=nb_entry.waka_kana,
        corrected_position=pos,
    )


def _find_missing_char_fields(rec: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Return list of `(field_key, field_label_ja, full_value)` containing `■`."""
    hits: list[tuple[str, str, str]] = []
    for field_key, field_label in TARGET_TEXT_FIELDS:
        val = (
            extract_notes_text(rec.get("notes"))
            if field_key == "notes"
            else str(rec.get(field_key) or "")
        )
        if "■" in val:
            hits.append((field_key, field_label, val))
    return hits


def _extract_snippet_around(text: str, needle: str, radius: int = 12) -> str:
    """Extract a contextual excerpt around the first occurrence of `needle`."""
    idx = text.find(needle)
    if idx == -1:
        return text
    start = max(0, idx - radius)
    end = min(len(text), idx + len(needle) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def _find_nearest_non_empty_author(
    number: int,
    honka_by_num: Mapping[int, Mapping[str, Any]],
) -> tuple[int | None, str]:
    """Walk backwards from `number - 1` to find the nearest poem with non-empty author."""
    cursor = number - 1
    while cursor >= 1:
        rec = honka_by_num.get(cursor)
        if rec is None:
            return None, ""
        author = str(rec.get("author") or "").strip()
        if author:
            return cursor, author
        cursor -= 1
    return None, ""


def _build_missing_char_item(
    poem: PoemFullRecord,
    prev_poem: PoemFullRecord | None,
    next_poem: PoemFullRecord | None,
    hits: Sequence[tuple[str, str, str]],
    same_value_numbers: Mapping[str, list[int]],
) -> ChecklistItem:
    """Build checklist item for a `■` missing-character poem."""
    field_labels = "・".join(label for _, label, _ in hits)
    category_label = f"`■` 欠字（{field_labels}）"

    snippets: list[str] = []
    details: list[str] = []
    for _, field_label, full_val in hits:
        snippet = _extract_snippet_around(full_val, "■", radius=14)
        snippets.append(f"{field_label}「{snippet}」")
        details.append(
            f"該当箇所（{field_label}）: 「`{full_val}`」（抜粋: `{snippet}`）"
            if snippet != full_val
            else f"該当箇所（{field_label}）: 「`{full_val}`」"
        )
        peers = [n for n in same_value_numbers.get(full_val, []) if n != poem.number]
        if peers:
            peer_str = ", ".join(f"#{n}" for n in peers)
            details.append(
                f"同一表記の出現歌: {peer_str} と同一文字列（岩波文庫で一致するかも併せて確認）"
            )

    if any("■子内親王" in val for _, _, val in hits) and poem.number in (16, 401):
        other_num = 401 if poem.number == 16 else 16
        details.append(
            f"補足: 詞書内の「■子内親王」（#{other_num} にも出現）の欠字1文字を確認。"
        )
    if poem.nb_number is not None:
        details.append(
            f"日文研照合メモ: 日文研 #{poem.nb_number} 作者=`{poem.nb_author_name} ({poem.nb_author_code})`（詞書および番号外作者999の欠字は日文研から補完不可のため岩波文庫で確認）"
        )

    summary = f"{' / '.join(snippets)} → 「■」に入る漢字を確認"
    question = "該当箇所の「`■`」に入る漢字は何か。"

    return ChecklistItem(
        order_index=0,
        category_key=CATEGORY_MISSING_CHAR,
        category_label=category_label,
        summary_point=summary,
        question_prompt=question,
        check_details=tuple(details),
        high_alert=False,
        poem=poem,
        prev_poem=prev_poem,
        next_poem=next_poem,
    )


def _build_empty_author_item(
    poem: PoemFullRecord,
    prev_poem: PoemFullRecord | None,
    next_poem: PoemFullRecord | None,
    honka_by_num: Mapping[int, Mapping[str, Any]],
    aligned_map: Mapping[int, NichibunkenEntry],
) -> ChecklistItem:
    """Build checklist item for an empty-author Class C poem."""
    category_label = "`author` 空文字・区分C"
    prev_num = poem.number - 1
    prev_author_raw = prev_poem.author.strip() if prev_poem is not None else ""
    is_consecutive_empty = prev_author_raw == ""
    next_is_empty = next_poem is not None and next_poem.author.strip() == ""

    nearest_num, nearest_author = _find_nearest_non_empty_author(
        poem.number, honka_by_num
    )
    nb_prev = aligned_map.get(prev_num)
    nb_nearest = aligned_map.get(nearest_num) if nearest_num is not None else None

    high_alert = bool(nb_prev is not None and nb_prev.author_code != "999")
    has_dream = "夢" in poem.kotobagaki
    has_oracle = ("詫宣" in poem.kotobagaki) or ("託宣" in poem.kotobagaki)

    details: list[str] = []
    if is_consecutive_empty:
        nearest_desc = (
            f"#{nearest_num} `{nearest_author}`"
            if nearest_num is not None
            else "（該当なし）"
        )
        details.append(
            f"直前歌作者: #{prev_num} も `author` 空欄（連続空欄: #{prev_num}→#{poem.number}）。直近の非空欄作者は **{nearest_desc}**。"
        )
    else:
        details.append(
            f"直前歌作者: #{prev_num} `{prev_author_raw}`"
            + (
                f"（※次歌 #{poem.number + 1} も連続して `author` 空欄。直近非空欄は #{prev_num} `{prev_author_raw}`）"
                if next_is_empty
                else ""
            )
        )

    nb_cur_str = f"{poem.nb_author_name} ({poem.nb_author_code})"
    nb_prev_str = (
        f"{nb_prev.author_name} ({nb_prev.author_code})"
        if nb_prev is not None
        else "（照合不能）"
    )

    if high_alert:
        details.append(
            f"**【日文研照合・矛盾警告】**: 当該歌は日文研 `{nb_cur_str}` だが、直前歌 #{prev_num} は固有作者コード `{nb_prev_str}` を持つ。同一作者なら固有コードが付くはずのため、**前歌継承ではなく別作者（または作者表記なし）である可能性が極めて高い**。"
        )
    else:
        nb_note = (
            f"日文研照合メモ: 当該歌 `{nb_cur_str}`、直前歌 #{prev_num} `{nb_prev_str}`"
        )
        if is_consecutive_empty and nb_nearest is not None and nearest_num is not None:
            nb_note += (
                f"、直近非空欄 #{nearest_num} `{nb_nearest.author_name} ({nb_nearest.author_code})`"
            )
        nb_note += "（いずれも番号外作者999のため日文研から同一作者判定不可）。"
        details.append(nb_note)

    if has_dream:
        details.append(
            "【夢歌注記】: 詞書に「夢」を含む（夢中に出現した歌・霊夢歌）。前歌作者の継承ではなく、夢中の詠み手表記または作者表記なしになっている可能性が高い。"
        )
    if has_oracle:
        details.append(
            "【託宣注記】: 詞書に「詫宣（託宣）」を含む（神託の返歌）。前歌作者の継承ではなく、神詠・託宣（作者表記なし等）になっている可能性が高い。"
        )

    summary_tags: list[str] = []
    if high_alert:
        summary_tags.append("【矛盾警告】")
    if has_dream:
        summary_tags.append("【夢歌】")
    if has_oracle:
        summary_tags.append("【託宣】")
    if is_consecutive_empty:
        summary_tags.append(f"連続空欄(直近:#{nearest_num} {nearest_author})")
    else:
        summary_tags.append(f"前歌:#{prev_num} {prev_author_raw}")
        if next_is_empty:
            summary_tags.append(f"連続空欄開始(→#{poem.number + 1})")
    if high_alert and nb_prev is not None:
        summary_tags.append(f"日文研:{nb_prev.author_name}({nb_prev.author_code}) vs 999")

    summary = " / ".join(summary_tags)
    question = "岩波文庫での作者表記は何か（前歌と同じ／別作者／作者表記なし）。"

    return ChecklistItem(
        order_index=0,
        category_key=CATEGORY_EMPTY_AUTHOR_C,
        category_label=category_label,
        summary_point=summary,
        question_prompt=question,
        check_details=tuple(details),
        high_alert=high_alert,
        poem=poem,
        prev_poem=prev_poem,
        next_poem=next_poem,
    )


def _build_kotobagaki_odoriji_item(
    poem: PoemFullRecord,
    prev_poem: PoemFullRecord | None,
    next_poem: PoemFullRecord | None,
    excerpt: str,
    rationale: str,
) -> ChecklistItem:
    """Build checklist item for a kotobagaki `＋＋` verification target."""
    if excerpt not in poem.kotobagaki:
        raise ChecklistGenerationError(
            f"#{poem.number} の詞書に期待される抜粋 {excerpt!r} が見つかりません: "
            f"{poem.kotobagaki!r}"
        )
    category_label = "詞書内 `＋＋` 要確認"
    details = (
        f"該当箇所（詞書抜粋）: 「`{excerpt}`」",
        f"確認理由: {rationale}",
        "日文研照合メモ: 日文研データには詞書が収録されていないため、岩波文庫原本で表記を確認する必要がある。",
    )
    summary = f"詞書「{excerpt}」の原本表記を確認"
    question = f"詞書内の「`{excerpt}`」について、岩波文庫での表記は何か。"

    return ChecklistItem(
        order_index=0,
        category_key=CATEGORY_KOTOBAGAKI_ODORIJI,
        category_label=category_label,
        summary_point=summary,
        question_prompt=question,
        check_details=details,
        high_alert=False,
        poem=poem,
        prev_poem=prev_poem,
        next_poem=next_poem,
    )


def build_checklist_dataset(
    nijl_path: Path = DEFAULT_NIJL_PATH,
    nichibunken_path: Path = DEFAULT_CACHE_PATH,
    *,
    kotobagaki_odoriji_targets: Sequence[tuple[int, str, str]] = (
        DEFAULT_KOTOBAGAKI_ODORIJI_TARGETS
    ),
    strict_validate_targets: bool = True,
) -> ChecklistDataset:
    """Build the full Iwanami Bunko verification checklist dataset."""
    honka = load_nijl_honka(nijl_path)
    try:
        nb_dataset = load_nichibunken_dataset(
            cache_path=nichibunken_path, allow_fetch=False
        )
    except NichibunkenParseError as exc:
        raise ChecklistGenerationError(
            f"日文研HTMLの読み込みに失敗しました ({nichibunken_path}): {exc}"
        ) from exc

    return build_checklist_from_loaded(
        honka=honka,
        nb_dataset=nb_dataset,
        nijl_path=nijl_path,
        nichibunken_path=nichibunken_path,
        kotobagaki_odoriji_targets=kotobagaki_odoriji_targets,
        strict_validate_targets=strict_validate_targets,
    )


def build_checklist_from_loaded(
    honka: Sequence[Mapping[str, Any]],
    nb_dataset: NichibunkenDataset,
    *,
    nijl_path: Path = DEFAULT_NIJL_PATH,
    nichibunken_path: Path = DEFAULT_CACHE_PATH,
    kotobagaki_odoriji_targets: Sequence[tuple[int, str, str]] = (
        DEFAULT_KOTOBAGAKI_ODORIJI_TARGETS
    ),
    strict_validate_targets: bool = True,
) -> ChecklistDataset:
    """Assemble `ChecklistDataset` from already-loaded NIJL and Nichibunken data."""
    honka_sorted = sorted(honka, key=lambda r: int(r["number"]))
    honka_by_num: dict[int, Mapping[str, Any]] = {
        int(rec["number"]): rec for rec in honka_sorted
    }
    aligned_map = align_honka_to_nichibunken(honka_sorted, nb_dataset)
    section_ranges_by_id: dict[str, SectionRange] = {
        sr.section_id: sr for sr in nb_dataset.summary.section_ranges
    }

    full_records: dict[int, PoemFullRecord] = {
        int(rec["number"]): build_poem_full_record(
            rec, aligned_map[int(rec["number"])], section_ranges_by_id
        )
        for rec in honka_sorted
    }
    boundary_corrections = sum(
        1 for fr in full_records.values() if fr.corrected_position.is_nijl_mismatch
    )

    # 1. Detect missing-char `■` targets
    missing_hits_by_num: dict[int, list[tuple[str, str, str]]] = {}
    same_value_numbers: dict[str, list[int]] = {}
    unique_missing_values: set[str] = set()
    for rec in honka_sorted:
        hits = _find_missing_char_fields(rec)
        if hits:
            num = int(rec["number"])
            missing_hits_by_num[num] = hits
            for _, _, full_val in hits:
                unique_missing_values.add(full_val)
                same_value_numbers.setdefault(full_val, []).append(num)

    # 2. Detect empty-author Class C targets (empty author, no notes, NB code == 999)
    empty_author_c_nums: list[int] = []
    for rec in honka_sorted:
        if str(rec.get("author") or "").strip() != "":
            continue
        if extract_notes_text(rec.get("notes")):
            continue
        num = int(rec["number"])
        nb_entry = aligned_map[num]
        if nb_entry.author_code == "999":
            empty_author_c_nums.append(num)

    # 3. Validate kotobagaki `＋＋` target numbers exist
    odoriji_target_map: dict[int, tuple[str, str]] = {}
    for num, excerpt, rationale in kotobagaki_odoriji_targets:
        if num not in full_records:
            raise ChecklistGenerationError(
                f"詞書内＋＋対象歌 #{num} がNIJL本編データに存在しません"
            )
        odoriji_target_map[num] = (excerpt, rationale)

    missing_nums = tuple(sorted(missing_hits_by_num.keys()))
    empty_c_nums = tuple(sorted(empty_author_c_nums))
    odoriji_nums = tuple(sorted(odoriji_target_map.keys()))

    # Verify disjointness across the 3 target sets
    all_raw_nums = list(missing_nums) + list(empty_c_nums) + list(odoriji_nums)
    if len(all_raw_nums) != len(set(all_raw_nums)):
        dupes = sorted(n for n in set(all_raw_nums) if all_raw_nums.count(n) > 1)
        raise ChecklistGenerationError(
            f"要確認歌の対象区分間で重複が検出されました: {dupes}"
        )

    if strict_validate_targets:
        if missing_nums != EXPECTED_MISSING_CHAR_NUMBERS:
            raise ChecklistGenerationError(
                f"■欠字の対象歌が期待値と一致しません: "
                f"actual={missing_nums}, expected={EXPECTED_MISSING_CHAR_NUMBERS}"
            )
        if empty_c_nums != EXPECTED_EMPTY_AUTHOR_C_NUMBERS:
            raise ChecklistGenerationError(
                f"author空文字・区分Cの対象歌が期待値と一致しません: "
                f"actual={empty_c_nums}, expected={EXPECTED_EMPTY_AUTHOR_C_NUMBERS}"
            )
        if odoriji_nums != EXPECTED_KOTOBAGAKI_ODORIJI_NUMBERS:
            raise ChecklistGenerationError(
                f"詞書内＋＋の対象歌が期待値と一致しません: "
                f"actual={odoriji_nums}, expected={EXPECTED_KOTOBAGAKI_ODORIJI_NUMBERS}"
            )

    # Assemble all items in ascending poem-number order
    raw_items: list[ChecklistItem] = []
    for num in sorted(set(all_raw_nums)):
        poem = full_records[num]
        prev_poem = full_records.get(num - 1)
        next_poem = full_records.get(num + 1)
        if num in missing_hits_by_num:
            item = _build_missing_char_item(
                poem=poem,
                prev_poem=prev_poem,
                next_poem=next_poem,
                hits=missing_hits_by_num[num],
                same_value_numbers=same_value_numbers,
            )
        elif num in odoriji_target_map:
            excerpt, rationale = odoriji_target_map[num]
            item = _build_kotobagaki_odoriji_item(
                poem=poem,
                prev_poem=prev_poem,
                next_poem=next_poem,
                excerpt=excerpt,
                rationale=rationale,
            )
        else:
            item = _build_empty_author_item(
                poem=poem,
                prev_poem=prev_poem,
                next_poem=next_poem,
                honka_by_num=honka_by_num,
                aligned_map=aligned_map,
            )
        raw_items.append(item)

    indexed_items = tuple(
        ChecklistItem(
            order_index=idx,
            category_key=item.category_key,
            category_label=item.category_label,
            summary_point=item.summary_point,
            question_prompt=item.question_prompt,
            check_details=item.check_details,
            high_alert=item.high_alert,
            poem=item.poem,
            prev_poem=item.prev_poem,
            next_poem=item.next_poem,
        )
        for idx, item in enumerate(raw_items, start=1)
    )

    return ChecklistDataset(
        nijl_path=nijl_path,
        nichibunken_path=nichibunken_path,
        total_honka=len(honka_sorted),
        aligned_honka=len(aligned_map),
        volume_boundary_correction_count=boundary_corrections,
        missing_char_poem_count=len(missing_nums),
        missing_char_unique_pattern_count=len(unique_missing_values),
        empty_author_c_count=len(empty_c_nums),
        kotobagaki_odoriji_count=len(odoriji_nums),
        items=indexed_items,
    )
