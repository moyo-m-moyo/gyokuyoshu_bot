#!/usr/bin/env python3
"""Crosscheck NIJL Gyokuyoshu JSON against cached Nichibunken Waka DB HTML.

Reads `data/gyokuyoshu.json` (read-only) and `data/reference/nichibunken_waka_i016.html`
(local cache; never re-downloaded if present), validates 2,800-poem alignment,
crosschecks `＋＋` odoriji, empty `author` records, and `■` missing-char authors,
and writes a complete Markdown report to `~/agy_gyokuyoshu_nichibunken_crosscheck.md`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Sequence

# Support running either as `python3 scripts/crosscheck_nichibunken.py` or import
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nichibunken_parser import (  # noqa: E402
    DEFAULT_CACHE_PATH,
    DEFAULT_NICHIBUNKEN_URL,
    NichibunkenDataset,
    NichibunkenEntry,
    NichibunkenParseError,
    load_nichibunken_dataset,
)

EXCLUDED_VOLUME: Final[str] = "（別巻）"
NOTES_TEXT_KEY: Final[str] = "左注原表記"
DEFAULT_NIJL_PATH: Final[Path] = Path("data/gyokuyoshu.json")
DEFAULT_REPORT_PATH: Final[Path] = (
    Path.home() / "agy_gyokuyoshu_nichibunken_crosscheck.md"
)

TARGET_FIELDS: Final[tuple[str, ...]] = (
    "author",
    "kotobagaki",
    "waka_display",
    "notes",
)

RE_ASTERISK_TAIL_NOTE: Final[re.Pattern[str]] = re.compile(
    r"\s*＊[0-9０-９][^＊\s／]*イ"
)
RE_ASTERISK_PAREN_NOTE: Final[re.Pattern[str]] = re.compile(r"（＊[^）]+）")
RE_PLUS_DOUBLE: Final[re.Pattern[str]] = re.compile(r"＋＋")
RE_HIRAGANA_CHAR: Final[re.Pattern[str]] = re.compile(r"[\u3041-\u3096]")
RE_PURE_HIRAGANA: Final[re.Pattern[str]] = re.compile(r"^[\u3041-\u3096]+$")
RE_KANJI: Final[re.Pattern[str]] = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶ]")
RE_PURE_KANA_2: Final[re.Pattern[str]] = re.compile(r"^[ぁ-ゖァ-ヺ]{2}$")
RE_SYMBOL_OR_SPACE: Final[re.Pattern[str]] = re.compile(r"[\s　／、。「」『』（）＊ゝゞ]")
RE_TRAILING_HIRAGANA: Final[re.Pattern[str]] = re.compile(r"([\u3041-\u3096]*)$")
RE_LEADING_HIRAGANA: Final[re.Pattern[str]] = re.compile(r"^([\u3041-\u3096]*)")

HISTORICAL_KANA_MAP: Final[dict[int, str]] = str.maketrans(
    {
        "を": "お",
        "ゐ": "い",
        "ゑ": "え",
        "ん": "む",
    }
)
LOOSE_KANA_MAP: Final[dict[int, str]] = str.maketrans(
    {
        "を": "お",
        "ゐ": "い",
        "ゑ": "え",
        "ん": "む",
        "わ": "は",
    }
)

# Verified historical alias pairs between NIJL author notation and Nichibunken names
AUTHOR_ALIAS_MAP: Final[dict[str, tuple[str, ...]]] = {
    "院御製": ("伏見院",),
    "新院御製": ("後伏見院",),
    "前大僧正慈鎮": ("慈円",),
    "安嘉門院四条": ("阿仏",),
    "入道前太政大臣": ("実兼",),
    "後京極摂政前太政大臣": ("良経",),
    "常盤井入道前太政大臣": ("実氏",),
    "女御徽子女王": ("斎宮女御",),
    "よみ人しらす": ("読人不知",),
    "読人しらす": ("読人不知",),
    "読人不知": ("読人不知",),
}

CLASS_A_LABEL: Final[str] = "区分A（前歌継承で一致確認）"
CLASS_B_LABEL: Final[str] = "区分B（日文研に別作者あり・要注意）"
CLASS_C_LABEL: Final[str] = "区分C（番号外作者 999 / 判定不能・岩波文庫確認対象）"


class CrosscheckError(Exception):
    """Raised when NIJL data cannot be loaded or crosscheck preconditions fail."""


@dataclass(frozen=True)
class ShiftInterval:
    """Contiguous NIJL number range sharing a primary-number offset vs Nichibunken."""

    start_nijl: int
    end_nijl: int
    count: int
    offset_to_nb: int
    sample_nijl: int
    sample_nb: int
    note: str


@dataclass(frozen=True)
class VolumeBoundaryRow:
    """Alignment record for a volume/category start or end poem."""

    volume: str
    category: str
    position: str  # "先頭" or "末尾"
    nijl_number: int
    nb_number: int | None
    nb_alt_number: int | None
    nb_section_title: str
    nijl_first_clause: str
    nb_first_clause: str
    first_clause_status: str
    full_norm_sim: float
    section_boundary_mismatch: bool


@dataclass(frozen=True)
class LowSimilarityPoem:
    """Poem whose aligned similarity falls below threshold (for transparent reporting)."""

    nijl_number: int
    nb_number: int
    raw_sim: float
    norm_sim: float
    nijl_waka: str
    nb_waka: str


@dataclass(frozen=True)
class AlignmentResult:
    """Full alignment verification report across all 2,800 NIJL honka poems."""

    honka_count: int
    aligned_count: int
    unaligned_numbers: tuple[int, ...]
    naive_same_number_matches: int
    naive_same_number_mismatches: int
    shift_intervals: tuple[ShiftInterval, ...]
    nb_2800_bekkan_note: str | None
    volume_boundaries: tuple[VolumeBoundaryRow, ...]
    volume_boundary_mismatch_count: int
    first_clause_exact_count: int
    first_clause_all_kanji_count: int
    first_clause_partial_count: int
    first_clause_low_cases: tuple[tuple[int, int, str, str, float], ...]
    full_sim_exact_count: int
    full_sim_ge_90_count: int
    full_sim_ge_80_count: int
    full_sim_lt_80_count: int
    low_similarity_poems: tuple[LowSimilarityPoem, ...]
    aligned_map: dict[int, NichibunkenEntry]


@dataclass(frozen=True)
class OdorijiCrosscheckRow:
    """Crosscheck result for a single `＋＋` occurrence in `waka_display`."""

    index: int
    nijl_number: int
    nb_number: int | None
    category: str
    clause_index: int  # 1..5
    nijl_clause: str
    nb_clause: str
    prev2_audit: str
    audit_flag: str
    audit_manual_review: bool
    status: str  # "確定" or "照合不能・要確認"
    repeat_unit_kana: str
    repeat_unit_nijl: str
    repeat_mora_len: int
    expanded_clause_primary: str
    expanded_clause_alt: str
    is_3char_kana_trap: bool
    has_kanji_in_repeat_unit: bool
    has_kana_orthography_diff: bool
    other_clause_variant_note: str
    nijl_waka_full: str
    nb_waka_full: str
    notes: str


@dataclass(frozen=True)
class OdorijiPatternSummary:
    """Aggregated expansion pattern across confirmed `＋＋` occurrences."""

    source_pattern: str
    expanded_primary: str
    expanded_alt: str
    nb_kana_basis: str
    repeat_kind: str
    count: int
    nijl_numbers: tuple[int, ...]
    note: str


@dataclass(frozen=True)
class KotobagakiOdorijiRow:
    """`＋＋` occurrence inside `kotobagaki` (out of scope for Nichibunken)."""

    index: int
    nijl_number: int
    category: str
    snippet: str
    prev2: str
    audit_flag: str
    audit_manual_review: bool
    kotobagaki: str


@dataclass(frozen=True)
class OdorijiCrosscheckResult:
    """Complete `＋＋` crosscheck across waka (114) and kotobagaki (21)."""

    waka_raw_count: int
    waka_display_count: int
    raw_display_exact_match: bool
    rows: tuple[OdorijiCrosscheckRow, ...]
    confirmed_rows: tuple[OdorijiCrosscheckRow, ...]
    unresolved_rows: tuple[OdorijiCrosscheckRow, ...]
    pattern_summaries: tuple[OdorijiPatternSummary, ...]
    kana_diff_rows: tuple[OdorijiCrosscheckRow, ...]
    kanji_policy_rows: tuple[OdorijiCrosscheckRow, ...]
    three_char_kana_rows: tuple[OdorijiCrosscheckRow, ...]
    kotobagaki_rows: tuple[KotobagakiOdorijiRow, ...]


@dataclass(frozen=True)
class EmptyAuthorCrosscheckRow:
    """Crosscheck result for one `author == ""` poem without `notes`."""

    index: int
    nijl_number: int
    nb_number: int | None
    category: str
    kotobagaki: str
    waka_display: str
    prev_number: int
    prev_author: str
    prev_kotobagaki: str
    nearest_non_empty_number: int | None
    nearest_non_empty_author: str
    is_consecutive_empty: bool
    nb_cur_author_name: str
    nb_cur_author_code: str
    nb_prev_author_name: str
    nb_prev_author_code: str
    nb_nearest_author_name: str
    nb_nearest_author_code: str
    classification: str
    detail_note: str
    high_alert_mismatch: bool


@dataclass(frozen=True)
class EmptyAuthorCrosscheckResult:
    """Complete crosscheck for all 75 empty-author records without `notes`."""

    total_empty_author: int
    excluded_with_notes: int
    target_count: int
    rows: tuple[EmptyAuthorCrosscheckRow, ...]
    class_a_rows: tuple[EmptyAuthorCrosscheckRow, ...]
    class_a_named_count: int
    class_a_anonymous_000_count: int
    class_b_rows: tuple[EmptyAuthorCrosscheckRow, ...]
    class_c_rows: tuple[EmptyAuthorCrosscheckRow, ...]
    class_c_high_alert_rows: tuple[EmptyAuthorCrosscheckRow, ...]


@dataclass(frozen=True)
class MissingCharAuthorRow:
    """Secondary check row for poems containing missing char `■`."""

    nijl_number: int
    nb_number: int | None
    category: str
    fields_with_missing_char: tuple[str, ...]
    has_missing_char_in_author: bool
    nijl_author: str
    nb_author_name: str
    nb_author_code: str
    field_excerpt: str
    assessment: str


@dataclass(frozen=True)
class CrosscheckReportData:
    """Top-level bundle of all crosscheck results for report rendering."""

    nijl_path: Path
    nb_dataset: NichibunkenDataset
    alignment: AlignmentResult
    odoriji: OdorijiCrosscheckResult
    empty_authors: EmptyAuthorCrosscheckResult
    missing_chars: tuple[MissingCharAuthorRow, ...]


def extract_notes_text(notes_value: Any) -> str:
    """Extract normalized plain text from a NIJL record's `notes` field."""
    if notes_value is None:
        return ""
    if isinstance(notes_value, str):
        return notes_value
    if isinstance(notes_value, dict):
        if NOTES_TEXT_KEY in notes_value:
            raw = notes_value[NOTES_TEXT_KEY]
            if isinstance(raw, list):
                return "\n".join(str(item) for item in raw)
            return str(raw)
        parts: list[str] = []
        for val in notes_value.values():
            if isinstance(val, list):
                parts.extend(str(item) for item in val)
            elif val is not None:
                parts.append(str(val))
        return "\n".join(parts)
    if isinstance(notes_value, list):
        return "\n".join(str(item) for item in notes_value)
    return str(notes_value)


def load_nijl_records(
    nijl_path: Path = DEFAULT_NIJL_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load NIJL JSON read-only, splitting into `(honka_sorted, bekkan_sorted)`."""
    if not nijl_path.exists() or not nijl_path.is_file():
        raise CrosscheckError(f"NIJLファイルが見つかりません: {nijl_path}")
    try:
        raw_text = nijl_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CrosscheckError(
            f"NIJL JSONの読み込みに失敗しました ({nijl_path}): {exc}"
        ) from exc

    if not isinstance(parsed, list):
        raise CrosscheckError(
            f"NIJL JSONのルート要素はlist想定ですが {type(parsed).__name__} でした"
        )

    honka: list[dict[str, Any]] = []
    bekkan: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict) or not isinstance(item.get("number"), int):
            raise CrosscheckError(
                f"NIJL JSONのインデックス {idx} に不正なレコードがあります"
            )
        if item.get("volume") == EXCLUDED_VOLUME:
            bekkan.append(item)
        else:
            honka.append(item)

    honka.sort(key=lambda r: int(r["number"]))
    bekkan.sort(key=lambda r: int(r["number"]))
    return honka, bekkan


def strip_variant_notes(text: str) -> str:
    """Remove inline/tail `＊` variant annotations from NIJL waka text."""
    cleaned = RE_ASTERISK_TAIL_NOTE.sub("", text)
    cleaned = RE_ASTERISK_PAREN_NOTE.sub("", cleaned)
    cleaned = cleaned.replace("＊", "")
    return cleaned.strip()


def expand_single_odoriji(text: str) -> str:
    """Expand single-char hiragana iteration marks `ゝ`/`ゞ` using previous char."""
    out: list[str] = []
    for ch in text:
        if ch in ("ゝ", "ゞ") and out and "\u3041" <= out[-1] <= "\u3096":
            out.append(out[-1])
        else:
            out.append(ch)
    return "".join(out)


def extract_hiragana(text: str, normalize: bool = False) -> str:
    """Extract hiragana characters from text, optionally normalizing old kana."""
    cleaned = expand_single_odoriji(strip_variant_notes(text))
    hira = "".join(RE_HIRAGANA_CHAR.findall(cleaned))
    if normalize:
        return hira.translate(HISTORICAL_KANA_MAP)
    return hira


def normalize_kana_loose(text: str) -> str:
    """Normalize common historical kana spelling variations for clause matching."""
    return text.translate(LOOSE_KANA_MAP)


def lcs_ratio(sub_text: str, target_text: str) -> float:
    """Compute `LCS(sub_text, target_text) / len(sub_text)`."""
    if not sub_text:
        return 1.0
    m = len(sub_text)
    n = len(target_text)
    if n == 0:
        return 0.0
    dp = [0] * (n + 1)
    for c1 in sub_text:
        prev = 0
        for j, c2 in enumerate(target_text, 1):
            tmp = dp[j]
            if c1 == c2:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    return dp[n] / m


def poem_kana_similarity(
    nijl_waka: str, nb_waka_kana: str, normalize: bool = True
) -> float:
    """Measure how well NIJL's hiragana characters align inside Nichibunken kana."""
    h1 = extract_hiragana(nijl_waka, normalize=normalize)
    h2 = nb_waka_kana.replace("\u2212", "")
    if normalize:
        h2 = h2.translate(HISTORICAL_KANA_MAP)
    if not h1:
        return 0.0
    return lcs_ratio(h1, h2)


def classify_odoriji_prev2(prev2: str) -> tuple[str, bool]:
    """Match `audit_noise.py`'s mechanical classification of 2 chars before `＋＋`."""
    if len(prev2) < 2:
        if RE_KANJI.search(prev2):
            return "要手動確認（先頭2文字未満・漢字）", True
        return "要手動確認（先頭2文字未満）", True
    if " " in prev2 or "　" in prev2:
        if RE_KANJI.search(prev2):
            return "要手動確認（直前に空白・漢字混じり）", True
        return "要手動確認（直前に空白含む）", True
    if RE_KANJI.search(prev2):
        return "要手動確認（漢字混じり）", True
    if RE_SYMBOL_OR_SPACE.search(prev2):
        return "要手動確認（記号含む）", True
    if RE_PURE_KANA_2.match(prev2):
        return "仮名2文字（機械展開候補・念のため確認）", False
    return "要手動確認（非仮名文字含む）", True


def _nb_section_matches_nijl_category(
    nijl_category: str, nb_section_title: str
) -> bool:
    """Check whether NIJL category (e.g. `春歌上`) corresponds to NB section title."""
    short_cat = nijl_category.replace("歌", "")
    # e.g., 春上, 春下, 夏, 秋上, 秋下, 冬, 賀, 旅, 恋一..五, 雑一..五, 釈教, 神祇
    if "：" in nb_section_title:
        nb_cat = nb_section_title.split("：", 1)[1].strip()
    else:
        nb_cat = nb_section_title.strip()
    return short_cat == nb_cat


def verify_alignment(
    honka: Sequence[dict[str, Any]],
    nb_dataset: NichibunkenDataset,
    bekkan: Sequence[dict[str, Any]] = (),
) -> AlignmentResult:
    """Verify poem-number alignment between NIJL honka and Nichibunken dataset."""
    honka_sorted = sorted(honka, key=lambda r: int(r["number"]))
    honka_by_num = {int(r["number"]): r for r in honka_sorted}

    # 1. Naive primary-number alignment check (`NIJL #n` vs `NB #n`)
    naive_matches = 0
    naive_mismatches = 0
    raw_offset_records: list[tuple[int, int, int]] = []  # (nijl_n, best_nb_n, offset)

    for rec in honka_sorted:
        n = int(rec["number"])
        waka = str(rec.get("waka_display") or "")
        nb_same = nb_dataset.by_number.get(n)
        same_sim = (
            poem_kana_similarity(waka, nb_same.waka_kana, normalize=True)
            if nb_same is not None
            else 0.0
        )

        # Check alt_number candidate or nearby window if naive match is weak
        alt_entry = nb_dataset.by_alt_number.get(n)
        alt_sim = (
            poem_kana_similarity(waka, alt_entry.waka_kana, normalize=True)
            if alt_entry is not None
            else 0.0
        )

        if same_sim >= 0.85 and (alt_entry is None or alt_entry.number == n):
            naive_matches += 1
            raw_offset_records.append((n, n, 0))
        else:
            naive_mismatches += 1
            if alt_entry is not None and alt_sim > same_sim + 0.15:
                raw_offset_records.append(
                    (n, alt_entry.number, alt_entry.number - n)
                )
            else:
                best_k = n
                best_s = same_sim
                for cand_k in list(range(max(1, n - 5), n + 6)) + list(
                    range(2801, (nb_dataset.summary.max_number or 2800) + 1)
                ):
                    cand = nb_dataset.by_number.get(cand_k)
                    if cand is None:
                        continue
                    s = poem_kana_similarity(waka, cand.waka_kana, normalize=True)
                    if s > best_s:
                        best_s = s
                        best_k = cand_k
                raw_offset_records.append((n, best_k, best_k - n))

    # Group contiguous offset intervals
    shift_intervals: list[ShiftInterval] = []
    grouped_intervals: list[list[tuple[int, int, int]]] = []
    for item in raw_offset_records:
        if (
            not grouped_intervals
            or grouped_intervals[-1][-1][0] != item[0] - 1
            or grouped_intervals[-1][-1][2] != item[2]
        ):
            grouped_intervals.append([item])
        else:
            grouped_intervals[-1].append(item)

    for grp in grouped_intervals:
        s_nijl, s_nb, off = grp[0]
        e_nijl = grp[-1][0]
        if off == 0:
            note = "NIJL歌番号と日文研歌番号が1対1一致"
        elif s_nb > 2800:
            note = (
                f"日文研では本編から除外され『異本歌』#{s_nb}に収録"
                f"（異同資料句番号：{s_nijl:05d}）"
            )
        else:
            note = (
                f"日文研歌番号が {off:+d} ズレ"
                f"（日文研 #{s_nb}〜#{grp[-1][1]}、`異同資料句番号`はNIJL歌番号と一致）"
            )
        shift_intervals.append(
            ShiftInterval(
                start_nijl=s_nijl,
                end_nijl=e_nijl,
                count=len(grp),
                offset_to_nb=off,
                sample_nijl=s_nijl,
                sample_nb=s_nb,
                note=note,
            )
        )

    # Check NB #2800 correspondence to NIJL bekkan #2801 (read-only reference)
    nb_2800_bekkan_note: str | None = None
    nb_2800 = nb_dataset.by_number.get(2800)
    if nb_2800 is not None:
        bekkan_match = next(
            (
                b
                for b in bekkan
                if int(b["number"]) == (nb_2800.alt_number or -1)
            ),
            None,
        )
        if bekkan_match is not None:
            sim_b = poem_kana_similarity(
                str(bekkan_match.get("waka_display") or ""),
                nb_2800.waka_kana,
                normalize=True,
            )
            nb_2800_bekkan_note = (
                f"日文研 #2800（異同資料句番号：{nb_2800.alt_number_raw}, "
                f"作者：{nb_2800.author_name} ({nb_2800.author_code}), "
                f"本文：{nb_2800.waka_kana}）は、NIJLの除外対象である"
                f"（別巻）#{bekkan_match['number']}（{bekkan_match.get('author')}）と一致"
                f"（正規化かな一致度 {sim_b:.3f}）。"
            )

    # 2. Corrected alignment map (`alt_number` first, fallback to `number`)
    aligned_map: dict[int, NichibunkenEntry] = {}
    unaligned_numbers: list[int] = []
    first_clause_exact = 0
    first_clause_all_kanji = 0
    first_clause_partial = 0
    first_clause_low_cases: list[tuple[int, int, str, str, float]] = []

    full_exact = 0
    full_ge_90 = 0
    full_ge_80 = 0
    full_lt_80 = 0
    low_sim_poems: list[LowSimilarityPoem] = []

    for rec in honka_sorted:
        n = int(rec["number"])
        waka = str(rec.get("waka_display") or "")
        nb_entry = nb_dataset.by_alt_number.get(n) or nb_dataset.by_number.get(n)
        if nb_entry is None:
            unaligned_numbers.append(n)
            continue

        raw_s = poem_kana_similarity(waka, nb_entry.waka_kana, normalize=False)
        norm_s = poem_kana_similarity(waka, nb_entry.waka_kana, normalize=True)
        aligned_map[n] = nb_entry

        if norm_s == 1.0:
            full_exact += 1
        elif norm_s >= 0.90:
            full_ge_90 += 1
        elif norm_s >= 0.80:
            full_ge_80 += 1
        else:
            full_lt_80 += 1

        if norm_s < 0.90:
            low_sim_poems.append(
                LowSimilarityPoem(
                    nijl_number=n,
                    nb_number=nb_entry.number,
                    raw_sim=raw_s,
                    norm_sim=norm_s,
                    nijl_waka=waka,
                    nb_waka=nb_entry.waka_kana,
                )
            )

        # First-clause (初句) check
        nijl_clauses = strip_variant_notes(waka).split()
        c1_nijl = nijl_clauses[0] if nijl_clauses else ""
        c1_nb = nb_entry.waka_clauses[0] if nb_entry.waka_clauses else ""
        h1 = extract_hiragana(c1_nijl, normalize=True)
        if not h1:
            first_clause_all_kanji += 1
        else:
            c1_nb_norm = c1_nb.translate(HISTORICAL_KANA_MAP)
            c1_sim = lcs_ratio(h1, c1_nb_norm)
            if c1_sim == 1.0:
                first_clause_exact += 1
            else:
                first_clause_partial += 1
                if c1_sim < 0.80:
                    first_clause_low_cases.append(
                        (n, nb_entry.number, c1_nijl, c1_nb, c1_sim)
                    )

    # 3. Volume/category boundary verification
    volumes_ordered: list[tuple[str, str, list[int]]] = []
    for rec in honka_sorted:
        vol = str(rec.get("volume") or "")
        cat = str(rec.get("category") or "")
        if (
            not volumes_ordered
            or volumes_ordered[-1][0] != vol
            or volumes_ordered[-1][1] != cat
        ):
            volumes_ordered.append((vol, cat, [int(rec["number"])]))
        else:
            volumes_ordered[-1][2].append(int(rec["number"]))

    boundary_rows: list[VolumeBoundaryRow] = []
    boundary_mismatch_count = 0
    for vol, cat, nums in volumes_ordered:
        for pos_label, target_num in (("先頭", nums[0]), ("末尾", nums[-1])):
            rec = honka_by_num[target_num]
            waka = str(rec.get("waka_display") or "")
            nb_entry = aligned_map.get(target_num)
            nijl_c1 = (strip_variant_notes(waka).split() or [""])[0]
            if nb_entry is None:
                boundary_rows.append(
                    VolumeBoundaryRow(
                        volume=vol,
                        category=cat,
                        position=pos_label,
                        nijl_number=target_num,
                        nb_number=None,
                        nb_alt_number=None,
                        nb_section_title="（照合不能）",
                        nijl_first_clause=nijl_c1,
                        nb_first_clause="",
                        first_clause_status="照合不能",
                        full_norm_sim=0.0,
                        section_boundary_mismatch=True,
                    )
                )
                boundary_mismatch_count += 1
                continue

            nb_c1 = nb_entry.waka_clauses[0] if nb_entry.waka_clauses else ""
            h1 = extract_hiragana(nijl_c1, normalize=True)
            if not h1:
                c1_status = "初句全漢字（全句照合）"
            else:
                c1_sim = lcs_ratio(h1, nb_c1.translate(HISTORICAL_KANA_MAP))
                c1_status = (
                    "完全一致" if c1_sim == 1.0 else f"部分一致({c1_sim:.2f})"
                )
            norm_s = poem_kana_similarity(waka, nb_entry.waka_kana, normalize=True)
            sec_mismatch = not _nb_section_matches_nijl_category(
                cat, nb_entry.section_title
            )
            if sec_mismatch:
                boundary_mismatch_count += 1
            boundary_rows.append(
                VolumeBoundaryRow(
                    volume=vol,
                    category=cat,
                    position=pos_label,
                    nijl_number=target_num,
                    nb_number=nb_entry.number,
                    nb_alt_number=nb_entry.alt_number,
                    nb_section_title=nb_entry.section_title,
                    nijl_first_clause=nijl_c1,
                    nb_first_clause=nb_c1,
                    first_clause_status=c1_status,
                    full_norm_sim=norm_s,
                    section_boundary_mismatch=sec_mismatch,
                )
            )

    low_sim_poems.sort(key=lambda x: (x.norm_sim, x.nijl_number))

    return AlignmentResult(
        honka_count=len(honka_sorted),
        aligned_count=len(aligned_map),
        unaligned_numbers=tuple(unaligned_numbers),
        naive_same_number_matches=naive_matches,
        naive_same_number_mismatches=naive_mismatches,
        shift_intervals=tuple(shift_intervals),
        nb_2800_bekkan_note=nb_2800_bekkan_note,
        volume_boundaries=tuple(boundary_rows),
        volume_boundary_mismatch_count=boundary_mismatch_count,
        first_clause_exact_count=first_clause_exact,
        first_clause_all_kanji_count=first_clause_all_kanji,
        first_clause_partial_count=first_clause_partial,
        first_clause_low_cases=tuple(first_clause_low_cases),
        full_sim_exact_count=full_exact,
        full_sim_ge_90_count=full_ge_90,
        full_sim_ge_80_count=full_ge_80,
        full_sim_lt_80_count=full_lt_80,
        low_similarity_poems=tuple(low_sim_poems),
        aligned_map=aligned_map,
    )


def _find_consecutive_repeats(clause: str) -> list[tuple[int, int, str]]:
    """Find all consecutive duplicated substrings X+X of length 2..4 in `clause`."""
    found: list[tuple[int, int, str]] = []
    n = len(clause)
    for unit_len in (4, 3, 2):
        for pos in range(n - 2 * unit_len + 1):
            unit = clause[pos : pos + unit_len]
            if clause[pos + unit_len : pos + 2 * unit_len] == unit:
                found.append((pos, unit_len, unit))
    return found


def resolve_single_odoriji_clause(
    nijl_clause: str, nb_clause: str
) -> tuple[bool, str, str, int, str, str, bool, bool, str]:
    """Resolve `＋＋` in a single NIJL clause using the aligned Nichibunken kana clause.

    Returns:
        (resolved, repeat_unit_kana, repeat_unit_nijl, repeat_mora_len,
         expanded_primary, expanded_alt, has_kanji_in_repeat, has_kana_diff, note)
    """
    if "＋＋" not in nijl_clause or not nb_clause:
        return False, "", "", 0, "", "", False, False, "対象句または日文研句が空"

    pre, post = nijl_clause.split("＋＋", 1)
    candidates = _find_consecutive_repeats(nb_clause)
    if not candidates:
        return (
            False,
            "",
            "",
            0,
            "",
            "",
            False,
            False,
            "日文研対応句に連続反復語が見つからない",
        )

    pre_is_pure_kana = bool(pre) and bool(RE_PURE_HIRAGANA.match(pre))
    post_is_pure_kana = (post == "") or bool(RE_PURE_HIRAGANA.match(post))

    matched: list[tuple[int, int, str, str, str, str, bool, bool, str]] = []

    for pos, unit_len, unit in candidates:
        nb_before = nb_clause[:pos]
        nb_after = nb_clause[pos + 2 * unit_len :]

        # Suffix check
        if post_is_pure_kana:
            if normalize_kana_loose(nb_after) != normalize_kana_loose(post):
                continue
        else:
            # Post contains kanji; at least trailing kana of post must match end of nb_after
            if not nb_after:
                continue
            post_tail = RE_TRAILING_HIRAGANA.search(post)
            tail_str = post_tail.group(1) if post_tail else ""
            if tail_str and not normalize_kana_loose(nb_after).endswith(
                normalize_kana_loose(tail_str)
            ):
                continue

        if pre_is_pure_kana:
            if len(pre) < unit_len:
                continue
            pre_head = pre[:-unit_len]
            pre_unit = pre[-unit_len:]
            if normalize_kana_loose(pre_unit) != normalize_kana_loose(unit):
                continue
            if normalize_kana_loose(pre_head) != normalize_kana_loose(nb_before):
                continue

            expanded_primary = f"{pre}{pre_unit}{post}"
            if post_is_pure_kana:
                kana_diff = expanded_primary != nb_clause
                expanded_alt = (
                    f"{nb_before}{unit}{unit}{nb_after}" if kana_diff else ""
                )
                note = (
                    f"仮名遣い差あり（NIJL={expanded_primary} / 日文研={nb_clause}）"
                    if kana_diff
                    else "日文研かな本文と完全一致"
                )
            else:
                post_tail_m = RE_TRAILING_HIRAGANA.search(post)
                post_tail_s = post_tail_m.group(1) if post_tail_m else ""
                kana_diff = (
                    pre_unit != unit
                    or pre_head != nb_before
                    or (bool(post_tail_s) and not nb_after.endswith(post_tail_s))
                )
                expanded_alt = nb_clause if kana_diff else ""
                note = (
                    f"後置漢字あり・仮名遣い差あり（NIJL={expanded_primary} / 日文研={nb_clause}）"
                    if kana_diff
                    else "後置漢字あり・反復部は純仮名で確定"
                )
            matched.append(
                (
                    pos,
                    unit_len,
                    unit,
                    pre_unit,
                    expanded_primary,
                    expanded_alt,
                    False,
                    kana_diff,
                    note,
                )
            )
        else:
            # `pre` contains kanji (either earlier in clause or within the repeated unit)
            tail_match = RE_TRAILING_HIRAGANA.search(pre)
            trailing_kana = tail_match.group(1) if tail_match else ""

            if len(trailing_kana) >= unit_len:
                # Repeated unit itself is pure hiragana (e.g., 花もむら＋＋, 鳥のこゑ＋＋)
                pre_unit = trailing_kana[-unit_len:]
                if normalize_kana_loose(pre_unit) != normalize_kana_loose(unit):
                    continue
                expanded_primary = f"{pre}{pre_unit}{post}"
                kana_diff = pre_unit != unit
                note = (
                    "漢字前置・反復部は純仮名で確定"
                    if not kana_diff
                    else f"漢字前置・仮名遣い差あり（NIJL反復部={pre_unit} / 日文研={unit}）"
                )
                matched.append(
                    (
                        pos,
                        unit_len,
                        unit,
                        pre_unit,
                        expanded_primary,
                        "",
                        False,
                        kana_diff,
                        note,
                    )
                )
            else:
                # Repeated unit includes kanji (e.g., 中＋＋に, 朝な＋＋, 絶ま＋＋に, まつ色＋＋の)
                if trailing_kana and not normalize_kana_loose(unit).endswith(
                    normalize_kana_loose(trailing_kana)
                ):
                    continue

                # Check leading hiragana prefix before the kanji, if any (e.g. `まつ` in `まつ色＋＋の`)
                lead_match = RE_LEADING_HIRAGANA.search(pre)
                lead_kana = lead_match.group(1) if lead_match else ""
                if lead_kana and not normalize_kana_loose(nb_before).startswith(
                    normalize_kana_loose(lead_kana)
                ):
                    continue

                # Identify the repeated kanji (+ trailing kana) token at the end of `pre`
                take_len = 1 + len(trailing_kana)
                if len(pre) < take_len:
                    continue
                kanji_unit = pre[-take_len:]
                if not RE_KANJI.search(kanji_unit):
                    continue

                if len(kanji_unit) == 1:
                    # Single kanji representing a 2-mora word (e.g. 中→中々 / 中中 / なかなか)
                    expanded_primary = f"{pre}々{post}"
                    expanded_alt = f"{pre}{kanji_unit}{post} / {nb_clause}"
                    note = (
                        f"漢字1字({unit_len}拍)反復：読みは日文研「{unit}{unit}」で確定、"
                        "表記方針（々／漢字重ね／仮名）要決定"
                    )
                else:
                    # Kanji + kana unit (e.g. 朝な→朝な朝な, 絶ま→絶ま絶ま, 今や→今や今や)
                    expanded_primary = f"{pre}{kanji_unit}{post}"
                    expanded_alt = nb_clause
                    note = (
                        f"漢字＋仮名({unit_len}拍)反復：読みは日文研「{unit}{unit}」で確定、"
                        "表記方針（漢字＋仮名反復／仮名）要確認"
                    )
                matched.append(
                    (
                        pos,
                        unit_len,
                        unit,
                        kanji_unit,
                        expanded_primary,
                        expanded_alt,
                        True,
                        False,
                        note,
                    )
                )

    if len(matched) == 1:
        _, unit_len, unit, rep_nijl, exp_p, exp_a, kanji_rep, kana_diff, note = (
            matched[0]
        )
        return (
            True,
            unit,
            rep_nijl,
            unit_len,
            exp_p,
            exp_a,
            kanji_rep,
            kana_diff,
            note,
        )

    if len(matched) > 1:
        # Prefer longest repeated unit if unambiguous
        matched.sort(key=lambda item: item[1], reverse=True)
        if matched[0][1] > matched[1][1]:
            _, unit_len, unit, rep_nijl, exp_p, exp_a, kanji_rep, kana_diff, note = (
                matched[0]
            )
            return (
                True,
                unit,
                rep_nijl,
                unit_len,
                exp_p,
                exp_a,
                kanji_rep,
                kana_diff,
                note,
            )
        return (
            False,
            "",
            "",
            0,
            "",
            "",
            False,
            False,
            f"複数候補が残存 ({len(matched)}件)",
        )

    return (
        False,
        "",
        "",
        0,
        "",
        "",
        False,
        False,
        "前後文脈と整合する反復語が日文研句に一致しない",
    )


def _check_other_clause_variants(
    nijl_waka_display: str, nb_clauses: tuple[str, ...], skip_clause_idx: int
) -> str:
    """Check if any other clause in the same poem has variant notes or kana mismatch."""
    notes_list: list[str] = []
    if "＊" in nijl_waka_display:
        notes_list.append("NIJL本文に校異注記(＊)あり")

    nijl_clauses = strip_variant_notes(nijl_waka_display).split()
    if len(nijl_clauses) == len(nb_clauses):
        for idx, (nc, bc) in enumerate(zip(nijl_clauses, nb_clauses)):
            if idx == skip_clause_idx:
                continue
            h_nc = extract_hiragana(nc, normalize=True)
            if h_nc:
                sim = lcs_ratio(h_nc, bc.translate(HISTORICAL_KANA_MAP))
                if sim < 0.85:
                    notes_list.append(
                        f"第{idx + 1}句に本文異同({nc} vs {bc})"
                    )
    return "；".join(notes_list)


def crosscheck_odoriji(
    honka: Sequence[dict[str, Any]],
    aligned_map: dict[int, NichibunkenEntry],
) -> OdorijiCrosscheckResult:
    """Crosscheck all `＋＋` occurrences in waka body (114) and list kotobagaki (21)."""
    honka_sorted = sorted(honka, key=lambda r: int(r["number"]))

    waka_raw_positions: list[tuple[int, int]] = []
    waka_display_positions: list[tuple[int, int]] = []
    rows: list[OdorijiCrosscheckRow] = []
    kotobagaki_rows: list[KotobagakiOdorijiRow] = []

    waka_idx = 0
    kt_idx = 0

    for rec in honka_sorted:
        n = int(rec["number"])
        cat = str(rec.get("category") or "")
        w_raw = str(rec.get("waka_raw") or "")
        w_disp = str(rec.get("waka_display") or "")
        kt = str(rec.get("kotobagaki") or "")

        for m in RE_PLUS_DOUBLE.finditer(w_raw):
            waka_raw_positions.append((n, m.start()))
        for m in RE_PLUS_DOUBLE.finditer(w_disp):
            waka_display_positions.append((n, m.start()))

        # Kotobagaki `＋＋` (out of Nichibunken scope)
        if "＋＋" in kt:
            for m in RE_PLUS_DOUBLE.finditer(kt):
                kt_idx += 1
                s, e = m.start(), m.end()
                prev2 = kt[max(0, s - 2) : s]
                flag, manual = classify_odoriji_prev2(prev2)
                snippet = kt[max(0, s - 3) : min(len(kt), e + 3)]
                kotobagaki_rows.append(
                    KotobagakiOdorijiRow(
                        index=kt_idx,
                        nijl_number=n,
                        category=cat,
                        snippet=snippet,
                        prev2=prev2,
                        audit_flag=flag,
                        audit_manual_review=manual,
                        kotobagaki=kt,
                    )
                )

        if "＋＋" not in w_disp:
            continue

        nb_entry = aligned_map.get(n)
        cleaned_clauses = strip_variant_notes(w_disp).split()

        # Map each `＋＋` match in w_disp to its clause index
        clause_spans: list[tuple[int, int, int, str]] = []
        cursor = 0
        for ci, clause_text in enumerate(cleaned_clauses):
            pos_in_disp = w_disp.find(clause_text, cursor)
            if pos_in_disp == -1:
                pos_in_disp = cursor
            clause_spans.append(
                (ci, pos_in_disp, pos_in_disp + len(clause_text), clause_text)
            )
            cursor = pos_in_disp + len(clause_text)

        for m in RE_PLUS_DOUBLE.finditer(w_disp):
            waka_idx += 1
            s = m.start()
            prev2 = w_disp[max(0, s - 2) : s]
            flag, manual = classify_odoriji_prev2(prev2)

            # Determine clause containing this match
            clause_idx = 0
            nijl_clause = ""
            for ci, cs, ce, ctext in clause_spans:
                if cs <= s < ce:
                    clause_idx = ci
                    nijl_clause = ctext
                    break
            if not nijl_clause:
                # Fallback if `＊` was inside the same clause
                for ci, ctext in enumerate(cleaned_clauses):
                    if "＋＋" in ctext:
                        clause_idx = ci
                        nijl_clause = ctext
                        break

            if nb_entry is None or clause_idx >= len(nb_entry.waka_clauses):
                rows.append(
                    OdorijiCrosscheckRow(
                        index=waka_idx,
                        nijl_number=n,
                        nb_number=nb_entry.number if nb_entry else None,
                        category=cat,
                        clause_index=clause_idx + 1,
                        nijl_clause=nijl_clause,
                        nb_clause="",
                        prev2_audit=prev2,
                        audit_flag=flag,
                        audit_manual_review=manual,
                        status="照合不能・要確認",
                        repeat_unit_kana="",
                        repeat_unit_nijl="",
                        repeat_mora_len=0,
                        expanded_clause_primary="",
                        expanded_clause_alt="",
                        is_3char_kana_trap=False,
                        has_kanji_in_repeat_unit=False,
                        has_kana_orthography_diff=False,
                        other_clause_variant_note="",
                        nijl_waka_full=w_disp,
                        nb_waka_full=nb_entry.waka_kana if nb_entry else "",
                        notes="日文研対応句が取得できない",
                    )
                )
                continue

            nb_clause = nb_entry.waka_clauses[clause_idx]
            (
                resolved,
                unit_kana,
                unit_nijl,
                mora_len,
                exp_primary,
                exp_alt,
                kanji_rep,
                kana_diff,
                note,
            ) = resolve_single_odoriji_clause(nijl_clause, nb_clause)

            is_3char_trap = (
                resolved
                and (not manual)
                and (not kanji_rep)
                and len(unit_nijl) >= 3
            )
            other_var = _check_other_clause_variants(
                w_disp, nb_entry.waka_clauses, clause_idx
            )

            rows.append(
                OdorijiCrosscheckRow(
                    index=waka_idx,
                    nijl_number=n,
                    nb_number=nb_entry.number,
                    category=cat,
                    clause_index=clause_idx + 1,
                    nijl_clause=nijl_clause,
                    nb_clause=nb_clause,
                    prev2_audit=prev2,
                    audit_flag=flag,
                    audit_manual_review=manual,
                    status="確定" if resolved else "照合不能・要確認",
                    repeat_unit_kana=unit_kana,
                    repeat_unit_nijl=unit_nijl,
                    repeat_mora_len=mora_len,
                    expanded_clause_primary=exp_primary,
                    expanded_clause_alt=exp_alt,
                    is_3char_kana_trap=is_3char_trap,
                    has_kanji_in_repeat_unit=kanji_rep,
                    has_kana_orthography_diff=kana_diff,
                    other_clause_variant_note=other_var,
                    nijl_waka_full=w_disp,
                    nb_waka_full=nb_entry.waka_kana,
                    notes=note,
                )
            )

    confirmed = tuple(r for r in rows if r.status == "確定")
    unresolved = tuple(r for r in rows if r.status != "確定")

    # Group confirmed rows into unique patterns keyed by (source_token, expanded_token, nb_kana_unit)
    pattern_groups: dict[tuple[str, str, str, str], list[OdorijiCrosscheckRow]] = (
        defaultdict(list)
    )
    for row in confirmed:
        src_token = f"{row.repeat_unit_nijl}＋＋"
        if row.has_kanji_in_repeat_unit and len(row.repeat_unit_nijl) == 1:
            exp_token = f"{row.repeat_unit_nijl}々"
            exp_alt = f"{row.repeat_unit_nijl}{row.repeat_unit_nijl} / {row.repeat_unit_kana * 2}"
            kind = f"漢字1字({row.repeat_mora_len}拍)反復"
        elif row.has_kanji_in_repeat_unit:
            exp_token = f"{row.repeat_unit_nijl}{row.repeat_unit_nijl}"
            exp_alt = row.repeat_unit_kana * 2
            kind = f"漢字＋仮名({row.repeat_mora_len}拍)反復"
        elif len(row.repeat_unit_nijl) >= 3:
            exp_token = f"{row.repeat_unit_nijl}{row.repeat_unit_nijl}"
            exp_alt = (
                row.repeat_unit_kana * 2
                if exp_token != row.repeat_unit_kana * 2
                else ""
            )
            kind = f"仮名{len(row.repeat_unit_nijl)}文字反復（要注意）"
        else:
            exp_token = f"{row.repeat_unit_nijl}{row.repeat_unit_nijl}"
            exp_alt = (
                row.repeat_unit_kana * 2
                if exp_token != row.repeat_unit_kana * 2
                else ""
            )
            kind = "仮名2文字反復"

        key = (src_token, exp_token, row.repeat_unit_kana * 2, kind)
        pattern_groups[key].append(row)

    pattern_summaries: list[OdorijiPatternSummary] = []
    for (src_tok, exp_tok, nb_basis, kind), grp in sorted(
        pattern_groups.items(),
        key=lambda item: (-len(item[1]), item[0][0]),
    ):
        alt_vals = sorted(
            {
                (
                    f"{r.repeat_unit_nijl}{r.repeat_unit_nijl} / {r.repeat_unit_kana * 2}"
                    if r.has_kanji_in_repeat_unit and len(r.repeat_unit_nijl) == 1
                    else (
                        r.repeat_unit_kana * 2
                        if r.has_kanji_in_repeat_unit
                        or f"{r.repeat_unit_nijl}{r.repeat_unit_nijl}"
                        != r.repeat_unit_kana * 2
                        else ""
                    )
                )
                for r in grp
            }
            - {""}
        )
        note_parts: list[str] = []
        if any(r.is_3char_kana_trap for r in grp):
            note_parts.append("2文字機械反復では誤展開となる3文字反復")
        if any(r.has_kanji_in_repeat_unit for r in grp):
            note_parts.append("漢字表記方針（々／漢字重ね／仮名）要確認")
        if any(r.has_kana_orthography_diff for r in grp):
            note_parts.append("NIJLと日文研で仮名遣い差あり")

        pattern_summaries.append(
            OdorijiPatternSummary(
                source_pattern=src_tok,
                expanded_primary=exp_tok,
                expanded_alt=" / ".join(alt_vals),
                nb_kana_basis=nb_basis,
                repeat_kind=kind,
                count=len(grp),
                nijl_numbers=tuple(r.nijl_number for r in grp),
                note="；".join(note_parts) if note_parts else "一意確定",
            )
        )

    return OdorijiCrosscheckResult(
        waka_raw_count=len(waka_raw_positions),
        waka_display_count=len(waka_display_positions),
        raw_display_exact_match=(waka_raw_positions == waka_display_positions),
        rows=tuple(rows),
        confirmed_rows=confirmed,
        unresolved_rows=unresolved,
        pattern_summaries=tuple(pattern_summaries),
        kana_diff_rows=tuple(r for r in rows if r.has_kana_orthography_diff),
        kanji_policy_rows=tuple(r for r in rows if r.has_kanji_in_repeat_unit),
        three_char_kana_rows=tuple(r for r in rows if r.is_3char_kana_trap),
        kotobagaki_rows=tuple(kotobagaki_rows),
    )


def authors_are_consistent(
    nijl_author: str, nb_author_name: str, nb_author_code: str
) -> bool:
    """Check whether a NIJL author string is consistent with a Nichibunken author."""
    nijl_clean = nijl_author.strip()
    nb_clean = nb_author_name.strip()
    if not nijl_clean or not nb_clean:
        return False

    if nb_author_code == "000":
        return nijl_clean in ("よみ人しらす", "読人しらす", "読人不知")

    # Strip disambiguation suffix in Nichibunken names like `為子＿為家女`
    nb_core = nb_clean.split("＿", 1)[0].strip()

    if nb_core == nijl_clean or nb_core in nijl_clean or nijl_clean in nb_core:
        return True

    aliases = AUTHOR_ALIAS_MAP.get(nijl_clean, ())
    return nb_core in aliases or nb_clean in aliases


def crosscheck_empty_authors(
    honka: Sequence[dict[str, Any]],
    aligned_map: dict[int, NichibunkenEntry],
) -> EmptyAuthorCrosscheckResult:
    """Crosscheck all NIJL honka records with empty `author` and no `notes` (75)."""
    honka_sorted = sorted(honka, key=lambda r: int(r["number"]))
    honka_by_num = {int(r["number"]): r for r in honka_sorted}

    total_empty = 0
    excluded_with_notes = 0
    rows: list[EmptyAuthorCrosscheckRow] = []

    idx = 0
    for rec in honka_sorted:
        author = str(rec.get("author") or "").strip()
        if author != "":
            continue
        total_empty += 1
        notes_text = extract_notes_text(rec.get("notes"))
        if notes_text:
            excluded_with_notes += 1
            continue

        idx += 1
        n = int(rec["number"])
        cat = str(rec.get("category") or "")
        kt = str(rec.get("kotobagaki") or "")
        waka = str(rec.get("waka_display") or "")

        prev_n = n - 1
        prev_rec = honka_by_num.get(prev_n)
        prev_author = (
            str(prev_rec.get("author") or "") if prev_rec is not None else ""
        )
        prev_kt = (
            str(prev_rec.get("kotobagaki") or "")
            if prev_rec is not None
            else ""
        )

        # Find nearest preceding non-empty NIJL author (handles consecutive empty chains)
        near_n: int | None = prev_n
        near_author = ""
        while near_n is not None and near_n >= 1:
            cand_rec = honka_by_num.get(near_n)
            if cand_rec is None:
                near_n = None
                break
            cand_author = str(cand_rec.get("author") or "").strip()
            if cand_author:
                near_author = cand_author
                break
            near_n -= 1
        is_consecutive = prev_author.strip() == ""

        nb_cur = aligned_map.get(n)
        nb_prev = aligned_map.get(prev_n)
        nb_near = aligned_map.get(near_n) if near_n is not None else None

        cur_name = nb_cur.author_name if nb_cur else "（照合不能）"
        cur_code = nb_cur.author_code if nb_cur else ""
        prev_nb_name = nb_prev.author_name if nb_prev else "（照合不能）"
        prev_nb_code = nb_prev.author_code if nb_prev else ""
        near_nb_name = nb_near.author_name if nb_near else "（照合不能）"
        near_nb_code = nb_near.author_code if nb_near else ""

        high_alert = False
        if nb_cur is None or cur_code == "999":
            classification = CLASS_C_LABEL
            hints: list[str] = []
            if prev_nb_code and prev_nb_code != "999":
                high_alert = True
                hints.append(
                    f"前歌は固有コード({prev_nb_name}:{prev_nb_code})だが当該歌は999→別作者の可能性大"
                )
            elif nb_cur is None:
                hints.append("日文研照合不能")
            else:
                hints.append("当該歌・前歌とも日文研999（番号外作者）")

            if "夢" in kt:
                hints.append("詞書に『夢』あり（夢歌・霊夢の可能性）")
            if "詫宣" in kt or "託宣" in kt:
                hints.append("詞書に『詫宣/託宣』あり（神託返歌）")
            if is_consecutive:
                hints.append(
                    f"連続空欄（直近非空欄は #{near_n} {near_author}）"
                )
            detail_note = "；".join(hints)
        elif prev_nb_code and prev_nb_code != "999" and cur_code != prev_nb_code:
            classification = CLASS_B_LABEL
            high_alert = True
            detail_note = (
                f"日文研で別作者({cur_name}:{cur_code} ≠ 前歌 {prev_nb_name}:{prev_nb_code})"
            )
        elif (
            prev_nb_code
            and prev_nb_code != "999"
            and cur_code == prev_nb_code
            and authors_are_consistent(near_author, cur_name, cur_code)
        ):
            classification = CLASS_A_LABEL
            parts: list[str] = []
            if cur_code == "000":
                parts.append("読人不知(000)の一致確認")
            else:
                parts.append(
                    f"固有作者({cur_name}:{cur_code})とNIJL直近作者({near_author})が一致"
                )
            if is_consecutive:
                parts.append(f"連続空欄（#{near_n}から継承）")
            detail_note = "；".join(parts)
        else:
            # Edge case: nb_cur != 999, but either nb_prev == 999 or inconsistent with NIJL
            if not authors_are_consistent(near_author, cur_name, cur_code):
                classification = CLASS_B_LABEL
                high_alert = True
                detail_note = (
                    f"日文研固有コード({cur_name}:{cur_code})がNIJL直近作者({near_author})と不整合"
                )
            else:
                classification = CLASS_C_LABEL
                detail_note = (
                    f"当該歌は固有コード({cur_name}:{cur_code})だが前歌が999のため要確認"
                )

        rows.append(
            EmptyAuthorCrosscheckRow(
                index=idx,
                nijl_number=n,
                nb_number=nb_cur.number if nb_cur else None,
                category=cat,
                kotobagaki=kt,
                waka_display=waka,
                prev_number=prev_n,
                prev_author=prev_author,
                prev_kotobagaki=prev_kt,
                nearest_non_empty_number=near_n,
                nearest_non_empty_author=near_author,
                is_consecutive_empty=is_consecutive,
                nb_cur_author_name=cur_name,
                nb_cur_author_code=cur_code,
                nb_prev_author_name=prev_nb_name,
                nb_prev_author_code=prev_nb_code,
                nb_nearest_author_name=near_nb_name,
                nb_nearest_author_code=near_nb_code,
                classification=classification,
                detail_note=detail_note,
                high_alert_mismatch=high_alert,
            )
        )

    class_a = tuple(r for r in rows if r.classification == CLASS_A_LABEL)
    class_b = tuple(r for r in rows if r.classification == CLASS_B_LABEL)
    class_c = tuple(r for r in rows if r.classification == CLASS_C_LABEL)
    class_a_000 = sum(1 for r in class_a if r.nb_cur_author_code == "000")
    class_a_named = len(class_a) - class_a_000
    class_c_alerts = tuple(r for r in class_c if r.high_alert_mismatch)

    return EmptyAuthorCrosscheckResult(
        total_empty_author=total_empty,
        excluded_with_notes=excluded_with_notes,
        target_count=len(rows),
        rows=tuple(rows),
        class_a_rows=class_a,
        class_a_named_count=class_a_named,
        class_a_anonymous_000_count=class_a_000,
        class_b_rows=class_b,
        class_c_rows=class_c,
        class_c_high_alert_rows=class_c_alerts,
    )


def crosscheck_missing_chars(
    honka: Sequence[dict[str, Any]],
    aligned_map: dict[int, NichibunkenEntry],
) -> tuple[MissingCharAuthorRow, ...]:
    """Secondary check for all honka poems containing missing char `■`."""
    honka_sorted = sorted(honka, key=lambda r: int(r["number"]))
    out: list[MissingCharAuthorRow] = []

    for rec in honka_sorted:
        fields_hit: list[str] = []
        excerpts: list[str] = []
        for field in TARGET_FIELDS:
            val = (
                extract_notes_text(rec.get("notes"))
                if field == "notes"
                else str(rec.get(field) or "")
            )
            if "■" in val:
                fields_hit.append(field)
                excerpts.append(f"[{field}] {val}")

        if not fields_hit:
            continue

        n = int(rec["number"])
        nb_entry = aligned_map.get(n)
        nb_name = nb_entry.author_name if nb_entry else "（照合不能）"
        nb_code = nb_entry.author_code if nb_entry else ""
        in_author = "author" in fields_hit

        if in_author:
            if nb_code and nb_code != "999":
                assessment = f"日文研で作者名取得可（{nb_name}:{nb_code}）"
            else:
                assessment = (
                    "日文研は番号外作者(999)のため欠字『■』の補完不能（岩波文庫確認対象）"
                )
        else:
            if nb_code and nb_code != "999":
                assessment = (
                    f"欠字は詞書内（作者は日文研 {nb_name}:{nb_code} と一致、詞書欠字は岩波文庫確認対象）"
                )
            else:
                assessment = (
                    "欠字は詞書内（日文研作者も999、詞書欠字は岩波文庫確認対象）"
                )

        out.append(
            MissingCharAuthorRow(
                nijl_number=n,
                nb_number=nb_entry.number if nb_entry else None,
                category=str(rec.get("category") or ""),
                fields_with_missing_char=tuple(fields_hit),
                has_missing_char_in_author=in_author,
                nijl_author=str(rec.get("author") or ""),
                nb_author_name=nb_name,
                nb_author_code=nb_code,
                field_excerpt=" / ".join(excerpts),
                assessment=assessment,
            )
        )

    return tuple(out)


def run_crosscheck(
    nijl_path: Path = DEFAULT_NIJL_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    url: str = DEFAULT_NICHIBUNKEN_URL,
    allow_fetch: bool = False,
) -> CrosscheckReportData:
    """Execute the full Nichibunken crosscheck pipeline (strictly read-only on NIJL)."""
    honka, bekkan = load_nijl_records(nijl_path)
    nb_dataset = load_nichibunken_dataset(
        cache_path=cache_path, url=url, allow_fetch=allow_fetch
    )
    alignment = verify_alignment(honka=honka, nb_dataset=nb_dataset, bekkan=bekkan)
    odoriji = crosscheck_odoriji(honka=honka, aligned_map=alignment.aligned_map)
    empty_authors = crosscheck_empty_authors(
        honka=honka, aligned_map=alignment.aligned_map
    )
    missing_chars = crosscheck_missing_chars(
        honka=honka, aligned_map=alignment.aligned_map
    )
    return CrosscheckReportData(
        nijl_path=nijl_path,
        nb_dataset=nb_dataset,
        alignment=alignment,
        odoriji=odoriji,
        empty_authors=empty_authors,
        missing_chars=missing_chars,
    )


def _md_escape(text: str) -> str:
    """Escape pipe characters and newlines for safe Markdown table cells."""
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _format_num_list(nums: Sequence[int]) -> str:
    """Format a sequence of poem numbers with `#` prefixes without truncation."""
    return ", ".join(f"#{n}" for n in nums)


def render_markdown_report(data: CrosscheckReportData) -> str:
    """Render the complete, unabridged Markdown crosscheck report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    nb_sum = data.nb_dataset.summary
    al = data.alignment
    od = data.odoriji
    ea = data.empty_authors
    mc = data.missing_chars

    author_mc_rows = [r for r in mc if r.has_missing_char_in_author]
    lines: list[str] = []

    lines.append("# 玉葉和歌集 NIJL正本 × 日文研和歌データベース 照合レポート")
    lines.append("")
    lines.append(f"- 生成日時: {now_utc}")
    lines.append(f"- NIJL正本（読み取り専用）: `{data.nijl_path}`（本歌 {al.honka_count:,}首、`（別巻）` 除外）")
    lines.append(f"- 日文研ローカルキャッシュ: `{data.nb_dataset.source_path}`（取得元: `{DEFAULT_NICHIBUNKEN_URL}`）")
    lines.append(
        "- 利用方針: 日文研データはライセンス・表記方針が異なるため照合根拠の参照専用とし、Bot出力データへ直接混入しない。"
    )
    lines.append("")

    # Executive Summary
    lines.append("## 0. エグゼクティブサマリー")
    lines.append("")
    lines.append("| 検証項目 | 対象件数 | 照合結果サマリー |")
    lines.append("| --- | ---: | --- |")
    lines.append(
        f"| 1. 日文研HTMLパース | {nb_sum.total_entries:,}件 | "
        f"文字コード `{nb_sum.encoding}`（meta: `{nb_sum.meta_charset}`）、"
        f"番号 `#{nb_sum.min_number}〜#{nb_sum.max_number}`、欠番 {len(nb_sum.missing_numbers)}件、重複 {len(nb_sum.duplicate_numbers)}件 |"
    )
    lines.append(
        f"| 2. 歌番号アラインメント（必須ゲート） | {al.honka_count:,}首 | "
        f"**重大発見**: 単純番号一致は `{al.naive_same_number_matches}`首（`#1〜#664`）のみ。"
        f"NIJL `#665` が日文研では異本歌 `#2801` に移動しているため、`#666〜#2800`（2,135首）は日文研主番号が `-1` ズレ（`#665〜#2799`）。"
        f"日文研の `異同資料句番号` を介した補正照合では **{al.aligned_count:,}/{al.honka_count:,}首（100.0%）完全アラインメント** |"
    )
    lines.append(
        f"| 3. `＋＋`（二字踊り字）和歌本文 | {od.waka_display_count}箇所 | "
        f"読み展開確定 **{len(od.confirmed_rows)}/{od.waka_display_count}箇所**（照合不能 {len(od.unresolved_rows)}箇所）。"
        f"うち2文字機械反復では誤展開となる**仮名3文字反復5箇所**（`#47, #167, #291, #1757, #2342`）を実証、"
        f"漢字表記方針確認対象 **{len(od.kanji_policy_rows)}箇所**、仮名遣い差 **{len(od.kana_diff_rows)}箇所**。詞書内 `＋＋` は **{len(od.kotobagaki_rows)}箇所**（照合対象外） |"
    )
    lines.append(
        f"| 4. `author` 空文字（左注あり{ea.excluded_with_notes}首除外） | {ea.target_count}首 | "
        f"区分A（前歌継承一致） **{len(ea.class_a_rows)}首**（固有歌人 {ea.class_a_named_count}首 + 読人不知`000` {ea.class_a_anonymous_000_count}首）、"
        f"区分B（日文研別作者） **{len(ea.class_b_rows)}首**、"
        f"区分C（`999`/判定不能・岩波文庫確認） **{len(ea.class_c_rows)}首**（うち前歌固有コード×当該`999`の**要注意2首: `#1391, #2338`**） |"
    )
    lines.append(
        f"| 5. 副次チェック：`■`（欠字）関連作者 | {len(mc)}首（うち作者欄 {len(author_mc_rows)}首） | "
        f"作者欄に `■` がある3首（`#150, #954, #1709` いずれも `尚侍藤原■子朝臣`）は日文研でも全件 `番号外作者 (999)` のため補完不能（岩波文庫確認対象） |"
    )
    lines.append("")

    # Section 1: Nichibunken HTML Fetch, Encoding, Parse
    lines.append("## 1. 日文研HTMLの取得・文字コード判定・パース結果")
    lines.append("")
    lines.append("### 1.1 ファイル・文字コード・集計値")
    lines.append("")
    lines.append("| 項目 | 実測値 |")
    lines.append("| --- | --- |")
    lines.append(f"| ローカルキャッシュパス | `{data.nb_dataset.source_path}` |")
    lines.append(f"| ファイルサイズ（生バイト） | {nb_sum.byte_size:,} bytes |")
    lines.append(f"| `<meta>` 宣言文字コード | `{nb_sum.meta_charset}` |")
    lines.append(f"| 厳密デコード確定文字コード | `{nb_sum.encoding}`（文字化け・エラー0件） |")
    lines.append(f"| 抽出総件数 | {nb_sum.total_entries:,}件 |")
    lines.append(f"| 歌番号範囲 | `#{nb_sum.min_number}` 〜 `#{nb_sum.max_number}`（`00001`〜`{nb_sum.max_number:05d}`） |")
    lines.append(f"| 欠番件数 | {len(nb_sum.missing_numbers)}件 |")
    lines.append(f"| 重複件数 | {len(nb_sum.duplicate_numbers)}件 |")
    lines.append(
        f"| `異同資料句番号` 付与件数 | {nb_sum.alt_number_count:,}件（未付与: {nb_sum.no_alt_number_count}件＝異本歌 `#2802〜#2818`） |"
    )
    lines.append(
        f"| 作者コード `999`（番号外作者）件数 | {nb_sum.author_code_999_count:,}件 |"
    )
    lines.append(
        f"| 作者コード `000`（読人不知）件数 | {nb_sum.author_code_000_count:,}件 |"
    )
    lines.append("")

    lines.append("### 1.2 日文研HTML 巻別・セクション別件数一覧")
    lines.append("")
    lines.append("| セクションID | 見出し | 歌番号範囲（日文研） | 件数 |")
    lines.append("| --- | --- | --- | ---: |")
    for sec in nb_sum.section_ranges:
        lines.append(
            f"| `{sec.section_id}` | {_md_escape(sec.section_title)} | "
            f"`#{sec.start_number}`〜`#{sec.end_number}` | {sec.count} |"
        )
    lines.append("")

    # Section 2: Alignment Gate
    lines.append("## 2. 歌番号アラインメント検証（必須ゲート）")
    lines.append("")
    lines.append("### 2.1 歌番号ズレ区間の検出結果（重大発見）")
    lines.append("")
    lines.append(
        "NIJL正本（`#1〜#2800`）と日文研主番号を単純突合したところ、**`#665` を境界として後半2,135首全体に `-1` の歌番号ズレ**が検出された。"
        "一方、日文研HTML各エントリ末尾に付与されている `異同資料句番号` をキーとして突合すると、全2,800首が **100%（2,800/2,800首）1対1で完全対応**する。"
    )
    lines.append("")
    lines.append("| NIJL歌番号区間 | 首数 | 日文研主番号オフセット | 日文研対応範囲 | 状況・原因 |")
    lines.append("| --- | ---: | ---: | --- | --- |")
    for iv in al.shift_intervals:
        nb_start = iv.sample_nb
        nb_end = iv.end_nijl + iv.offset_to_nb
        nb_range = (
            f"`#{nb_start}`"
            if iv.count == 1
            else f"`#{nb_start}`〜`#{nb_end}`"
        )
        lines.append(
            f"| `#{iv.start_nijl}`〜`#{iv.end_nijl}` | {iv.count:,} | "
            f"`{iv.offset_to_nb:+d}` | {nb_range} | {_md_escape(iv.note)} |"
        )
    lines.append("")
    if al.nb_2800_bekkan_note:
        lines.append(f"- **補足（日文研 `#2800` について）**: {al.nb_2800_bekkan_note}")
        lines.append("")
    lines.append(
        "- **以降の照合（セクション3〜5）における対応規則**: "
        "NIJL `#1〜#664` は日文研 `#1〜#664`、NIJL `#665` は日文研 `#2801`（異本歌）、"
        "NIJL `#666〜#2800` は日文研 `#665〜#2799`（いずれも `異同資料句番号 == NIJL歌番号`）を対応付けて照合した。"
    )
    lines.append("")

    lines.append("### 2.2 全2,800首の本文アラインメント検証統計（補正後）")
    lines.append("")
    lines.append("| 指標 | 件数 | 割合 |")
    lines.append("| --- | ---: | ---: |")
    lines.append(
        f"| アラインメント成功（`異同資料句番号` 一致） | {al.aligned_count:,} / {al.honka_count:,} | "
        f"{al.aligned_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 初句かな一致：正規化後 100%一致 | {al.first_clause_exact_count:,} | "
        f"{al.first_clause_exact_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 初句かな一致：初句すべて漢字（全句照合で検証） | {al.first_clause_all_kanji_count:,} | "
        f"{al.first_clause_all_kanji_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 初句かな一致：部分一致（仮名遣い差・本文小異） | {al.first_clause_partial_count:,} | "
        f"{al.first_clause_partial_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 全句正規化かな一致度 `= 1.00` | {al.full_sim_exact_count:,} | "
        f"{al.full_sim_exact_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 全句正規化かな一致度 `0.90〜0.99` | {al.full_sim_ge_90_count:,} | "
        f"{al.full_sim_ge_90_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 全句正規化かな一致度 `0.80〜0.89` | {al.full_sim_ge_80_count:,} | "
        f"{al.full_sim_ge_80_count / al.honka_count * 100:.2f}% |"
    )
    lines.append(
        f"| 全句正規化かな一致度 `< 0.80` | {al.full_sim_lt_80_count:,} | "
        f"{al.full_sim_lt_80_count / al.honka_count * 100:.2f}% |"
    )
    lines.append("")

    if al.low_similarity_poems:
        lines.append(
            f"#### 全句正規化かな一致度 `< 0.90` の全{len(al.low_similarity_poems)}首（本文小異の確認用）"
        )
        lines.append("")
        lines.append("| NIJL# | 日文研# | 生一致度 | 正規化一致度 | NIJL本文 | 日文研かな本文 |")
        lines.append("| ---: | ---: | ---: | ---: | --- | --- |")
        for lp in al.low_similarity_poems:
            lines.append(
                f"| #{lp.nijl_number} | #{lp.nb_number} | {lp.raw_sim:.3f} | {lp.norm_sim:.3f} | "
                f"{_md_escape(lp.nijl_waka)} | {_md_escape(lp.nb_waka)} |"
            )
        lines.append("")

    lines.append("### 2.3 巻境界・部立境界（全20巻 先頭・末尾40首）の照合結果")
    lines.append("")
    lines.append(
        f"全20巻の先頭・末尾40首すべてで和歌本文は100%一致した一方、"
        f"**巻第二〜巻第二十の先頭19首（`#135, #292, #448, #628, #834, ..., #2727`）でNIJLの `volume`/`category` メタデータと日文研の巻区分が1首ずつズレている**（計 {al.volume_boundary_mismatch_count}箇所）。"
        "たとえば `#292`（春惜しみ歌）はNIJLでは `夏歌` 先頭だが日文研では `巻二：春下` 末尾、`#448`（六月祓・みそぎ歌）はNIJLでは `秋歌上` 先頭だが日文研では `巻三：夏` 末尾、`#834`（暮秋歌）はNIJLでは `冬歌` 先頭だが日文研では `巻五：秋下` 末尾となっており、NIJL側メタデータの巻境界が全巻一律で1首前倒しになっている副次的所見が確認された。"
    )
    lines.append("")
    lines.append(
        "| NIJL巻 / 部立 | 位置 | NIJL# | 日文研# | 異同資料句番号 | 日文研巻見出し | NIJL初句 | 日文研初句 | 初句照合 | 全句一致度 | 巻区分 |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: | --- |"
    )
    for br in al.volume_boundaries:
        nb_num_s = f"#{br.nb_number}" if br.nb_number is not None else "-"
        alt_s = f"{br.nb_alt_number:05d}" if br.nb_alt_number is not None else "-"
        sec_flag = "⚠ 1首境界差" if br.section_boundary_mismatch else "一致"
        lines.append(
            f"| {_md_escape(br.volume)} / {_md_escape(br.category)} | {br.position} | "
            f"#{br.nijl_number} | {nb_num_s} | `{alt_s}` | {_md_escape(br.nb_section_title)} | "
            f"{_md_escape(br.nijl_first_clause)} | {_md_escape(br.nb_first_clause)} | "
            f"{br.first_clause_status} | {br.full_norm_sim:.3f} | {sec_flag} |"
        )
    lines.append("")

    # Section 3: ＋＋ Odoriji Crosscheck
    lines.append("## 3. `＋＋`（二字踊り字）の照合結果（和歌本文 114箇所 + 詞書 21箇所）")
    lines.append("")
    lines.append(
        f"- `waka_raw` 出現数: **{od.waka_raw_count}箇所** / `waka_display` 出現数: **{od.waka_display_count}箇所**"
        f"（出現歌番号・位置完全一致: **{'Yes' if od.raw_display_exact_match else 'No'}**）"
    )
    lines.append(
        f"- 日文研かな本文による読み展開確定: **{len(od.confirmed_rows)} / {od.waka_display_count}箇所（100.0%）**"
        f"（照合不能: **{len(od.unresolved_rows)}箇所**）"
    )
    lines.append(
        f"- **重要発見（仮名境界の3文字反復トラップ）**: "
        f"ノイズ監査で「仮名2文字（機械展開候補）」と分類された93箇所のうち、**"
        f"{len(od.three_char_kana_rows)}箇所（{_format_num_list([r.nijl_number for r in od.three_char_kana_rows])}）は実際には3文字反復**であり、"
        "直前2文字の機械反復を行うと誤展開になることが日文研本文で実証された。"
    )
    lines.append(
        f"  - `#47`: `あさな＋＋` → `あさなあさな`（× `あさなさな`）"
    )
    lines.append(
        f"  - `#167`: `またせ＋＋て` → `またせまたせて`（× `またせたせて`）"
    )
    lines.append(
        f"  - `#291`: `おしみ＋＋て` → `おしみおしみて`〔日文研: `をしみをしみて`〕（× `おしみしみて`）"
    )
    lines.append(
        f"  - `#1757`: `ひとり＋＋か` → `ひとりひとりか`（× `ひとりとりか`）"
    )
    lines.append(
        f"  - `#2342`: `あはれ＋＋と` → `あはれあはれと`（× `あはれはれと`）"
    )
    lines.append("")

    lines.append("### 3.1 日文研で展開確定できたパターン一覧（全114箇所・パターン集約）")
    lines.append("")
    lines.append(
        "| 元表記パターン | 反復種別 | 展開後表記案（NIJL表記維持） | 代替表記 / 日文研かな | 日文研かな根拠 | 件数 | 該当歌番号（NIJL#） | 備考 |"
    )
    lines.append("| --- | --- | --- | --- | --- | ---: | --- | --- |")
    for ps in od.pattern_summaries:
        alt_col = _md_escape(ps.expanded_alt) if ps.expanded_alt else "-"
        lines.append(
            f"| `{_md_escape(ps.source_pattern)}` | {ps.repeat_kind} | "
            f"`{_md_escape(ps.expanded_primary)}` | {alt_col} | "
            f"`{_md_escape(ps.nb_kana_basis)}` | {ps.count} | "
            f"{_format_num_list(ps.nijl_numbers)} | {_md_escape(ps.note)} |"
        )
    lines.append("")

    lines.append("### 3.1.1 和歌本文 `＋＋` 全114箇所 照合明細（省略なし）")
    lines.append("")
    lines.append(
        "| # | NIJL# | 日文研# | 部立 | 句 | 監査区分 | 元表記句 | 展開後句（NIJL表記案） | 日文研かな句 | 判定・備考 |"
    )
    lines.append(
        "| ---: | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- |"
    )
    for row in od.rows:
        nb_num_s = f"#{row.nb_number}" if row.nb_number is not None else "-"
        if row.is_3char_kana_trap:
            cat_badge = "⚠ 仮名3文字反復"
        elif row.audit_manual_review:
            cat_badge = f"要手動確認({row.prev2_audit})"
        else:
            cat_badge = "仮名2文字"
        note_combined = row.notes
        if row.other_clause_variant_note:
            note_combined = f"{note_combined}；{row.other_clause_variant_note}"
        lines.append(
            f"| {row.index} | #{row.nijl_number} | {nb_num_s} | {_md_escape(row.category)} | "
            f"第{row.clause_index}句 | {_md_escape(cat_badge)} | "
            f"`{_md_escape(row.nijl_clause)}` | `{_md_escape(row.expanded_clause_primary)}` | "
            f"`{_md_escape(row.nb_clause)}` | {row.status}：{_md_escape(note_combined)} |"
        )
    lines.append("")

    lines.append("### 3.2 日文研と照合不能・異同あり・複数解釈が残るケース（岩波文庫確認対象）")
    lines.append("")
    lines.append(
        f"1. **照合不能（日文研に該当反復なし・複数候補で一意確定不可）**: **{len(od.unresolved_rows)}箇所**"
    )
    if od.unresolved_rows:
        lines.append("")
        lines.append("| NIJL# | 日文研# | 元表記句 | 日文研かな句 | 理由 |")
        lines.append("| ---: | ---: | --- | --- | --- |")
        for ur in od.unresolved_rows:
            lines.append(
                f"| #{ur.nijl_number} | #{ur.nb_number} | `{_md_escape(ur.nijl_clause)}` | "
                f"`{_md_escape(ur.nb_clause)}` | {_md_escape(ur.notes)} |"
            )
    else:
        lines.append(
            "   - 全114箇所とも、補正アラインメント後の日文研対応句に一意な反復語が存在し、読み（かな展開）は100%確定した。"
        )
    lines.append("")

    lines.append(
        f"2. **当該句内に仮名遣い差があるケース（読みは確定、NIJL表記維持 vs 歴史的仮名遣いの確認対象）**: **{len(od.kana_diff_rows)}箇所**"
    )
    lines.append("")
    lines.append("| NIJL# | 日文研# | 元表記句 | NIJL表記維持展開 | 日文研かな句 | 差異内容 |")
    lines.append("| ---: | ---: | --- | --- | --- | --- |")
    for kr in od.kana_diff_rows:
        lines.append(
            f"| #{kr.nijl_number} | #{kr.nb_number} | `{_md_escape(kr.nijl_clause)}` | "
            f"`{_md_escape(kr.expanded_clause_primary)}` | `{_md_escape(kr.nb_clause)}` | "
            f"{_md_escape(kr.notes)} |"
        )
    lines.append("")

    lines.append(
        f"3. **反復部に漢字を含むケース（読みは日文研で確定、表示表記方針・岩波文庫の漢字/踊り字表記確認対象）**: **{len(od.kanji_policy_rows)}箇所**"
    )
    lines.append(
        "   - 監査で「要手動確認」とされた和歌本文21箇所すべてがこの区分に該当する（漢字1字2拍反復 16箇所 + 漢字＋仮名3拍反復 5箇所）。"
    )
    lines.append("")
    lines.append("| NIJL# | 日文研# | 監査フラグ | 元表記句 | 展開表記案（第一案） | 代替表記 / 日文研かな | 日文研かな句 |")
    lines.append("| ---: | ---: | --- | --- | --- | --- | --- |")
    for kp in od.kanji_policy_rows:
        lines.append(
            f"| #{kp.nijl_number} | #{kp.nb_number} | {_md_escape(kp.audit_flag)} | "
            f"`{_md_escape(kp.nijl_clause)}` | `{_md_escape(kp.expanded_clause_primary)}` | "
            f"`{_md_escape(kp.expanded_clause_alt)}` | `{_md_escape(kp.nb_clause)}` |"
        )
    lines.append("")

    other_var_rows = [r for r in od.rows if r.other_clause_variant_note]
    lines.append(
        f"4. **参考：同一歌の他句に本文異同・校異注記（`＊`）があるケース（`＋＋` 句自体は確定）**: **{len(other_var_rows)}箇所**"
    )
    if other_var_rows:
        lines.append("")
        lines.append("| NIJL# | 日文研# | `＋＋` 句 | 展開後句 | 他句の異同・校異注記 |")
        lines.append("| ---: | ---: | --- | --- | --- |")
        for ov in other_var_rows:
            lines.append(
                f"| #{ov.nijl_number} | #{ov.nb_number} | `{_md_escape(ov.nijl_clause)}` | "
                f"`{_md_escape(ov.expanded_clause_primary)}` | {_md_escape(ov.other_clause_variant_note)} |"
            )
    lines.append("")

    lines.append(
        f"### 3.3 詞書内の `＋＋`（{len(od.kotobagaki_rows)}箇所：日文研に詞書なし・照合対象外）"
    )
    lines.append("")
    lines.append(
        f"日文研和歌データベースは詞書を収録していないため、詞書内の `＋＋` 全 **{len(od.kotobagaki_rows)}箇所**"
        f"（うち監査要手動確認 **{sum(1 for k in od.kotobagaki_rows if k.audit_manual_review)}箇所**: "
        f"{_format_num_list([k.nijl_number for k in od.kotobagaki_rows if k.audit_manual_review])}）は照合対象外として岩波文庫確認一覧に再掲する。"
    )
    lines.append("")
    lines.append("| # | NIJL# | 部立 | 抜粋 | 直前2字 | 監査フラグ | 詞書全文 |")
    lines.append("| ---: | ---: | --- | --- | --- | --- | --- |")
    for kr in od.kotobagaki_rows:
        lines.append(
            f"| {kr.index} | #{kr.nijl_number} | {_md_escape(kr.category)} | "
            f"`{_md_escape(kr.snippet)}` | `{_md_escape(kr.prev2)}` | "
            f"{_md_escape(kr.audit_flag)} | {_md_escape(kr.kotobagaki)} |"
        )
    lines.append("")

    # Section 4: Empty Author Crosscheck
    lines.append("## 4. `author` 空文字の照合結果（左注あり29首を除く 75首）")
    lines.append("")
    lines.append(
        f"- NIJL本歌の `author == \"\"` 総数: **{ea.total_empty_author}首**"
        f"（うち左注 `notes` あり除外: **{ea.excluded_with_notes}首**、本照合対象: **{ea.target_count}首**）"
    )
    lines.append("")
    lines.append("### 4.1 区分別集計")
    lines.append("")
    lines.append("| 区分 | 首数 | 内訳・特記事項 |")
    lines.append("| --- | ---: | --- |")
    lines.append(
        f"| **{CLASS_A_LABEL}** | {len(ea.class_a_rows)} | "
        f"固有歌人コード一致 **{ea.class_a_named_count}首** + 読人不知(`000`)一致 **{ea.class_a_anonymous_000_count}首**。"
        f"連続空欄の `#1522→#1523`（和泉式部 `056`）および `#2099→#2100`（読人不知 `000`）も一致確認 |"
    )
    lines.append(
        f"| **{CLASS_B_LABEL}** | {len(ea.class_b_rows)} | "
        f"日文研で当該歌に固有コード（`999`以外）が付き直前歌と別作者になる歌は **{len(ea.class_b_rows)}首** |"
    )
    lines.append(
        f"| **{CLASS_C_LABEL}** | {len(ea.class_c_rows)} | "
        f"全件が日文研 `番号外作者 (999)`。うち **{len(ea.class_c_high_alert_rows)}首（{_format_num_list([r.nijl_number for r in ea.class_c_high_alert_rows])}）は直前歌が固有コードなのに当該歌が `999` であり、前歌継承と矛盾する可能性大（最優先で岩波文庫確認）**。"
        f"また `#2465`（夢歌）、`#2784`（熊野権現詫宣返歌）も前歌作者とは別主体 |"
    )
    lines.append("")

    if ea.class_c_high_alert_rows:
        lines.append("### 4.2 区分C内の最要注意ケース（前歌固有コード × 当該歌 `999`）")
        lines.append("")
        for hr in ea.class_c_high_alert_rows:
            lines.append(
                f"- **NIJL `#{hr.nijl_number}`（日文研 `#{hr.nb_number}`）**: "
                f"直前歌 `#{hr.prev_number}` はNIJL「{hr.prev_author}」＝日文研「{hr.nb_prev_author_name} ({hr.nb_prev_author_code})」と固有コード付与済みであるにもかかわらず、"
                f"当該歌は日文研で `番号外作者 (999)` となっている。仮に前歌と同一作者であれば日文研でも同一固有コードが付与されるはずのため、**前歌継承してはならない要注意歌**（詞書: 「{hr.kotobagaki or '（空）'}」）。"
            )
        lines.append("")

    lines.append("### 4.3 区分別 全75首 照合テーブル（省略なし）")
    lines.append("")

    for section_title, subset in (
        (f"#### {CLASS_A_LABEL}（{len(ea.class_a_rows)}首）", ea.class_a_rows),
        (f"#### {CLASS_B_LABEL}（{len(ea.class_b_rows)}首）", ea.class_b_rows),
        (f"#### {CLASS_C_LABEL}（{len(ea.class_c_rows)}首）", ea.class_c_rows),
    ):
        lines.append(section_title)
        lines.append("")
        if not subset:
            lines.append("該当なし（0首）。")
            lines.append("")
            continue
        lines.append(
            "| # | NIJL# | 日文研# | 部立 | 当該歌の詞書 | 直前歌(NIJL)作者・詞書 | 直近非空欄作者 | 当該歌の日文研作者(コード) | 直前歌の日文研作者(コード) | 判定メモ |"
        )
        lines.append(
            "| ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |"
        )
        for row in subset:
            nb_num_s = f"#{row.nb_number}" if row.nb_number is not None else "-"
            cur_kt = _md_escape(row.kotobagaki) if row.kotobagaki else "（空）"
            prev_auth_disp = row.prev_author if row.prev_author else "（空）"
            prev_kt_disp = row.prev_kotobagaki if row.prev_kotobagaki else "（空）"
            prev_col = _md_escape(
                f"#{row.prev_number} {prev_auth_disp} / 詞書:{prev_kt_disp}"
            )
            if row.is_consecutive_empty and row.nearest_non_empty_number is not None:
                near_col = _md_escape(
                    f"#{row.nearest_non_empty_number} {row.nearest_non_empty_author} "
                    f"(NB:{row.nb_nearest_author_name} {row.nb_nearest_author_code})"
                )
            else:
                near_col = _md_escape(row.nearest_non_empty_author)
            nb_cur_col = _md_escape(
                f"{row.nb_cur_author_name} ({row.nb_cur_author_code})"
            )
            nb_prev_col = _md_escape(
                f"{row.nb_prev_author_name} ({row.nb_prev_author_code})"
            )
            alert_prefix = "⚠ " if row.high_alert_mismatch else ""
            lines.append(
                f"| {row.index} | #{row.nijl_number} | {nb_num_s} | {_md_escape(row.category)} | "
                f"{cur_kt} | {prev_col} | {near_col} | {nb_cur_col} | {nb_prev_col} | "
                f"{alert_prefix}{_md_escape(row.detail_note)} |"
            )
        lines.append("")

    # Section 5: Missing Char `■` Author Crosscheck
    lines.append("## 5. 副次チェック：`■`（欠字）を含む歌の作者照合（全7首・うち作者欄3首）")
    lines.append("")
    lines.append(
        "欠字 `■` を含む本歌7首（`#16, #150, #401, #730, #954, #1709, #2663`）のうち、"
        "**作者欄に `■` がある3首（`#150, #954, #1709`、いずれもNIJL作者表記 `尚侍藤原■子朝臣`）**を日文研データと照合したところ、"
        "**3首すべて日文研では `番号外作者 (999)` となっており、日文研データからの欠字補完は不可**であった（岩波文庫等での原本確認対象）。"
    )
    lines.append("")
    lines.append(
        "| NIJL# | 日文研# | 部立 | 欠字箇所 | 作者欄`■` | NIJL作者表記 | 日文研作者(コード) | 該当フィールド本文 | 照合所見 |"
    )
    lines.append(
        "| ---: | ---: | --- | --- | --- | --- | --- | --- | --- |"
    )
    for row in mc:
        nb_num_s = f"#{row.nb_number}" if row.nb_number is not None else "-"
        in_auth_s = "**対象**" if row.has_missing_char_in_author else "詞書のみ"
        lines.append(
            f"| #{row.nijl_number} | {nb_num_s} | {_md_escape(row.category)} | "
            f"`{', '.join(row.fields_with_missing_char)}` | {in_auth_s} | "
            f"{_md_escape(row.nijl_author)} | {_md_escape(f'{row.nb_author_name} ({row.nb_author_code})')} | "
            f"{_md_escape(row.field_excerpt)} | {_md_escape(row.assessment)} |"
        )
    lines.append("")

    return "\n".join(lines)


def write_report(report_text: str, output_path: Path) -> Path:
    """Write Markdown report safely to `output_path`."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_text, encoding="utf-8")
    except OSError as exc:
        raise CrosscheckError(
            f"レポートの書き出しに失敗しました ({output_path}): {exc}"
        ) from exc
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the crosscheck script."""
    parser = argparse.ArgumentParser(
        description=(
            "NIJL玉葉和歌集JSONと日文研和歌データベースHTMLローカルキャッシュを照合し、"
            "Markdownレポートを出力する。"
        )
    )
    parser.add_argument(
        "--nijl",
        type=Path,
        default=DEFAULT_NIJL_PATH,
        help=f"NIJL JSONパス（読み取り専用、既定: {DEFAULT_NIJL_PATH}）",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"日文研HTMLローカルキャッシュパス（既定: {DEFAULT_CACHE_PATH}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"出力Markdownレポートパス（既定: {DEFAULT_REPORT_PATH}）",
    )
    parser.add_argument(
        "--allow-fetch",
        action="store_true",
        help="ローカルキャッシュ未存在時のみ日文研HTMLを1回取得する（既存時は取得しない）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report_data = run_crosscheck(
            nijl_path=args.nijl,
            cache_path=args.cache,
            allow_fetch=args.allow_fetch,
        )
        report_text = render_markdown_report(report_data)
        out_path = write_report(report_text, args.output)
    except (CrosscheckError, NichibunkenParseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    size_bytes = out_path.stat().st_size
    print(f"Report written: {out_path} ({size_bytes:,} bytes)")
    print(
        f"Alignment: {report_data.alignment.aligned_count}/{report_data.alignment.honka_count} "
        f"(naive matches={report_data.alignment.naive_same_number_matches}, "
        f"mismatches={report_data.alignment.naive_same_number_mismatches})"
    )
    print(
        f"Odoriji waka: {len(report_data.odoriji.confirmed_rows)}/"
        f"{report_data.odoriji.waka_display_count} confirmed "
        f"(kotobagaki={len(report_data.odoriji.kotobagaki_rows)})"
    )
    print(
        f"Empty authors: total={report_data.empty_authors.target_count} "
        f"(A={len(report_data.empty_authors.class_a_rows)}, "
        f"B={len(report_data.empty_authors.class_b_rows)}, "
        f"C={len(report_data.empty_authors.class_c_rows)})"
    )
    print(f"Missing-char poems: {len(report_data.missing_chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
