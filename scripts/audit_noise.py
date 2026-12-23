#!/usr/bin/env python3
"""Audit original-notation noise in Gyokuyoshu honka records (2,800 poems).

Reads `data/gyokuyoshu.json` in read-only mode, excludes `（別巻）` records,
extracts all target noise categories across fields, and writes a comprehensive
Markdown audit report for manual verification and cleansing specification.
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

TARGET_FIELDS: Final[tuple[str, ...]] = (
    "author",
    "kotobagaki",
    "waka_display",
    "notes",
)
EXCLUDED_VOLUME_DEFAULT: Final[str] = "（別巻）"
NOTES_TEXT_KEY: Final[str] = "左注原表記"
LONG_NOTE_THRESHOLD: Final[int] = 300

# Patterns for mechanical classification (non-authoritative; human review required)
RE_KOTOBAGAKI_RETURN_OR_SAME: Final[re.Pattern[str]] = re.compile(
    r"^(?:御?(?:返し|かへし|かえし)|同し?|おなし)"
)
RE_ASTERISK_TAIL_NOTE: Final[re.Pattern[str]] = re.compile(
    r"＊[0-9０-９][^＊\s／]*イ"
)
RE_ASTERISK_PAREN_NOTE: Final[re.Pattern[str]] = re.compile(r"（＊[^）]+）")
RE_PLUS_RUN: Final[re.Pattern[str]] = re.compile(r"＋+")
RE_KANJI: Final[re.Pattern[str]] = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶ]")
RE_PURE_KANA_2: Final[re.Pattern[str]] = re.compile(r"^[ぁ-ゖァ-ヺ]{2}$")
RE_SYMBOL_OR_SPACE: Final[re.Pattern[str]] = re.compile(r"[\s　／、。「」『』（）＊ゝゞ]")

ASTERISK_PATTERN_ORDER: Final[tuple[str, ...]] = (
    "末尾注記型（＊[0-9０-９]…イ）",
    "括弧併記型（（＊…））",
    "本文先頭・本文中の ＊ のみ（対応注記なし）",
    "その他",
)

EMPTY_AUTHOR_CLASS_ORDER: Final[tuple[str, ...]] = (
    "左注あり（霊夢・託宣等）",
    "詞書が『返し／御返し／同し…』",
    "その他",
)


class AuditError(Exception):
    """Raised when input data cannot be loaded or validated."""


@dataclass(frozen=True)
class MissingCharHit:
    number: int
    volume: str
    category: str
    author: str
    field: str
    full_text: str


@dataclass(frozen=True)
class EmptyAuthorRow:
    number: int
    category: str
    tentative_class: str
    sub_detail: str
    kotobagaki: str
    waka_display: str
    has_notes: bool
    notes_text: str
    prev_number: int
    prev_author: str | None
    prev_kotobagaki: str | None


@dataclass(frozen=True)
class AsteriskHit:
    number: int
    category: str
    field: str
    pattern_class: str
    asterisk_count: int
    full_text: str


@dataclass(frozen=True)
class OdorijiHit:
    number: int
    category: str
    field: str
    start: int
    end: int
    snippet: str
    prev2: str
    next1: str
    pattern_key: str
    expanded_snippet: str
    expanded_pair: str
    review_flag: str
    needs_manual_review: bool


@dataclass(frozen=True)
class StandalonePlusHit:
    number: int
    category: str
    field: str
    run_text: str
    snippet: str


@dataclass(frozen=True)
class NoteAuditRow:
    number: int
    category: str
    author: str
    notes_keys: tuple[str, ...]
    full_text: str
    char_len: int
    has_asterisk: bool
    has_double_plus: bool
    has_missing_char: bool
    exceeds_300: bool


@dataclass(frozen=True)
class AuditResult:
    input_path: Path
    total_records: int
    excluded_count: int
    excluded_volume: str
    honka_count: int
    missing_char_hits: tuple[MissingCharHit, ...]
    empty_author_rows: tuple[EmptyAuthorRow, ...]
    asterisk_hits: tuple[AsteriskHit, ...]
    odoriji_hits: tuple[OdorijiHit, ...]
    standalone_plus_hits: tuple[StandalonePlusHit, ...]
    halfwidth_plus_count: int
    note_rows: tuple[NoteAuditRow, ...]


def extract_notes_text(notes_value: Any) -> tuple[str, tuple[str, ...]]:
    """Extract normalized plain text and keys from a record's `notes` field."""
    if notes_value is None:
        return "", ()
    if isinstance(notes_value, str):
        return notes_value, ()
    if isinstance(notes_value, dict):
        keys = tuple(str(k) for k in notes_value.keys())
        if NOTES_TEXT_KEY in notes_value:
            raw = notes_value[NOTES_TEXT_KEY]
            if isinstance(raw, list):
                return "\n".join(str(item) for item in raw), keys
            return str(raw), keys
        parts: list[str] = []
        for val in notes_value.values():
            if isinstance(val, list):
                parts.extend(str(item) for item in val)
            elif val is not None:
                parts.append(str(val))
        return "\n".join(parts), keys
    if isinstance(notes_value, list):
        return "\n".join(str(item) for item in notes_value), ()
    return str(notes_value), ()


def get_field_text(record: dict[str, Any], field: str) -> str:
    """Return text representation for one of the four audited fields."""
    if field == "notes":
        text, _ = extract_notes_text(record.get("notes"))
        return text
    value = record.get(field)
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value)
    return value


def load_records(input_path: Path) -> list[dict[str, Any]]:
    """Load and validate JSON records from `gyokuyoshu.json` (read-only)."""
    if not input_path.exists():
        raise AuditError(f"入力ファイルが見つかりません: {input_path}")
    if not input_path.is_file():
        raise AuditError(f"入力パスが通常ファイルではありません: {input_path}")

    try:
        raw_text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditError(f"入力ファイルの読み込みに失敗しました: {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AuditError(f"JSON の構文解析に失敗しました: {exc}") from exc

    if not isinstance(parsed, list):
        raise AuditError(
            f"JSON ルート要素は list を想定していますが {type(parsed).__name__} でした"
        )

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise AuditError(
                f"インデックス {idx} の要素が dict ではありません: {type(item).__name__}"
            )
        if "number" not in item or not isinstance(item["number"], int):
            raise AuditError(
                f"インデックス {idx} のレコードに整数型の 'number' がありません"
            )
        validated.append(item)

    return validated


def classify_empty_author(kotobagaki: str, has_notes: bool) -> tuple[str, str]:
    """Mechanically categorize an empty-author record without asserting ground truth."""
    if has_notes:
        return "左注あり（霊夢・託宣等）", "左注あり"
    stripped = kotobagaki.strip()
    if stripped and RE_KOTOBAGAKI_RETURN_OR_SAME.search(stripped):
        return "詞書が『返し／御返し／同し…』", "詞書冒頭一致"
    if not stripped:
        return "その他", "詞書も空文字"
    return "その他", "詞書あり（上記以外）"


def classify_asterisk_pattern(text: str) -> str:
    """Classify variant-note `＊` usage pattern within a field."""
    has_tail = bool(RE_ASTERISK_TAIL_NOTE.search(text))
    has_paren = bool(RE_ASTERISK_PAREN_NOTE.search(text))

    if has_tail and has_paren:
        return "その他"
    if has_tail:
        return "末尾注記型（＊[0-9０-９]…イ）"
    if has_paren:
        return "括弧併記型（（＊…））"
    if "＊" in text:
        return "本文先頭・本文中の ＊ のみ（対応注記なし）"
    return "その他"


def classify_odoriji_prev2(prev2: str) -> tuple[str, bool]:
    """Classify the 2-char prefix before `＋＋` to highlight manual-review cases."""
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


def run_audit(
    records: Sequence[dict[str, Any]],
    input_path: Path,
    excluded_volume: str = EXCLUDED_VOLUME_DEFAULT,
) -> AuditResult:
    """Run all five noise audits on honka records (excluding separate volume)."""
    honka: list[dict[str, Any]] = [
        rec for rec in records if rec.get("volume") != excluded_volume
    ]
    honka.sort(key=lambda r: int(r["number"]))
    excluded_count = len(records) - len(honka)
    honka_by_number: dict[int, dict[str, Any]] = {
        int(rec["number"]): rec for rec in honka
    }

    missing_char_hits: list[MissingCharHit] = []
    empty_author_rows: list[EmptyAuthorRow] = []
    asterisk_hits: list[AsteriskHit] = []
    odoriji_hits: list[OdorijiHit] = []
    standalone_plus_hits: list[StandalonePlusHit] = []
    halfwidth_plus_count = 0
    note_rows: list[NoteAuditRow] = []

    for rec in honka:
        number = int(rec["number"])
        volume = str(rec.get("volume") or "")
        category = str(rec.get("category") or "")
        author = str(rec.get("author") or "")
        kotobagaki = str(rec.get("kotobagaki") or "")
        waka_display = str(rec.get("waka_display") or "")
        notes_text, notes_keys = extract_notes_text(rec.get("notes"))
        has_notes = bool(notes_text)

        # 1. Missing / gaiji character `■`
        for field in TARGET_FIELDS:
            text = get_field_text(rec, field)
            if "■" in text:
                missing_char_hits.append(
                    MissingCharHit(
                        number=number,
                        volume=volume,
                        category=category,
                        author=author,
                        field=field,
                        full_text=text,
                    )
                )

        # 2. Empty `author`
        if author.strip() == "":
            tentative_class, sub_detail = classify_empty_author(kotobagaki, has_notes)
            prev_num = number - 1
            prev_rec = honka_by_number.get(prev_num)
            prev_author = (
                str(prev_rec.get("author") or "") if prev_rec is not None else None
            )
            prev_kotobagaki = (
                str(prev_rec.get("kotobagaki") or "") if prev_rec is not None else None
            )
            empty_author_rows.append(
                EmptyAuthorRow(
                    number=number,
                    category=category,
                    tentative_class=tentative_class,
                    sub_detail=sub_detail,
                    kotobagaki=kotobagaki,
                    waka_display=waka_display,
                    has_notes=has_notes,
                    notes_text=notes_text,
                    prev_number=prev_num,
                    prev_author=prev_author,
                    prev_kotobagaki=prev_kotobagaki,
                )
            )

        # 3. Variant-note marker `＊`
        for field in TARGET_FIELDS:
            text = get_field_text(rec, field)
            if "＊" in text:
                asterisk_hits.append(
                    AsteriskHit(
                        number=number,
                        category=category,
                        field=field,
                        pattern_class=classify_asterisk_pattern(text),
                        asterisk_count=text.count("＊"),
                        full_text=text,
                    )
                )

        # 4. Two-character odoriji `＋＋` and standalone / abnormal `＋`
        for field in TARGET_FIELDS:
            text = get_field_text(rec, field)
            halfwidth_plus_count += text.count("+")
            if "＋" not in text:
                continue
            for match in RE_PLUS_RUN.finditer(text):
                run_text = match.group(0)
                start, end = match.start(), match.end()
                before3 = text[max(0, start - 3) : start]
                after3 = text[end : min(len(text), end + 3)]
                snippet = f"{before3}{run_text}{after3}"

                if run_text == "＋＋":
                    prev2 = text[max(0, start - 2) : start]
                    next1 = text[end : end + 1]
                    expanded_snippet = f"{before3}{prev2}{after3}"
                    expanded_pair = f"{prev2}{prev2}"
                    review_flag, needs_manual_review = classify_odoriji_prev2(prev2)
                    odoriji_hits.append(
                        OdorijiHit(
                            number=number,
                            category=category,
                            field=field,
                            start=start,
                            end=end,
                            snippet=snippet,
                            prev2=prev2,
                            next1=next1,
                            pattern_key=f"{prev2}＋＋{next1}",
                            expanded_snippet=expanded_snippet,
                            expanded_pair=expanded_pair,
                            review_flag=review_flag,
                            needs_manual_review=needs_manual_review,
                        )
                    )
                else:
                    standalone_plus_hits.append(
                        StandalonePlusHit(
                            number=number,
                            category=category,
                            field=field,
                            run_text=run_text,
                            snippet=snippet,
                        )
                    )

        # 5. Left notes `notes`
        if rec.get("notes") is not None and notes_text != "":
            char_len = len(notes_text)
            note_rows.append(
                NoteAuditRow(
                    number=number,
                    category=category,
                    author=author,
                    notes_keys=notes_keys,
                    full_text=notes_text,
                    char_len=char_len,
                    has_asterisk=("＊" in notes_text),
                    has_double_plus=("＋＋" in notes_text),
                    has_missing_char=("■" in notes_text),
                    exceeds_300=(char_len > LONG_NOTE_THRESHOLD),
                )
            )

    return AuditResult(
        input_path=input_path,
        total_records=len(records),
        excluded_count=excluded_count,
        excluded_volume=excluded_volume,
        honka_count=len(honka),
        missing_char_hits=tuple(missing_char_hits),
        empty_author_rows=tuple(empty_author_rows),
        asterisk_hits=tuple(asterisk_hits),
        odoriji_hits=tuple(odoriji_hits),
        standalone_plus_hits=tuple(standalone_plus_hits),
        halfwidth_plus_count=halfwidth_plus_count,
        note_rows=tuple(note_rows),
    )


def escape_md_cell(text: str) -> str:
    """Escape text safely for a single-line Markdown table cell without truncation."""
    escaped = text.replace("\\", "\\\\").replace("|", "\\|")
    escaped = escaped.replace("\r\n", "<br>").replace("\n", "<br>").replace("\r", "<br>")
    return escaped


def format_code_cell(text: str) -> str:
    """Wrap a short snippet/pattern in inline code so spaces remain visually obvious."""
    safe = text.replace("|", "\\|").replace("\r\n", "↵").replace("\n", "↵")
    if "`" in safe:
        return f"`` {safe} ``"
    return f"`{safe}`"


def format_optional_text(text: str | None, empty_label: str = "（空）") -> str:
    """Format nullable/empty strings clearly in Markdown tables."""
    if text is None:
        return "（該当なし）"
    if text == "":
        return empty_label
    return escape_md_cell(text)


def bool_mark(flag: bool) -> str:
    """Format boolean presence flag in Japanese."""
    return "あり" if flag else "なし"


def render_markdown_report(result: AuditResult) -> str:
    """Render the complete Markdown audit report (no omissions)."""
    lines: list[str] = []
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    missing_unique_poems = len({h.number for h in result.missing_char_hits})
    asterisk_unique_poems = len({h.number for h in result.asterisk_hits})
    odoriji_unique_poems = len({h.number for h in result.odoriji_hits})
    odoriji_unique_fields = len({(h.number, h.field) for h in result.odoriji_hits})
    odoriji_manual_hits = [h for h in result.odoriji_hits if h.needs_manual_review]
    notes_over_300 = [n for n in result.note_rows if n.exceeds_300]
    notes_max_len = max((n.char_len for n in result.note_rows), default=0)
    notes_min_len = min((n.char_len for n in result.note_rows), default=0)
    notes_avg_len = (
        sum(n.char_len for n in result.note_rows) / len(result.note_rows)
        if result.note_rows
        else 0.0
    )

    lines.append("# 玉葉和歌集 原表記ノイズ監査レポート（本歌2,800首）")
    lines.append("")
    lines.append(f"- 生成日時: {generated_at}")
    lines.append(f"- 入力ファイル（読み取り専用・未変更）: `{result.input_path}`")
    lines.append(
        f"- 対象範囲: 全 {result.total_records:,} 件から `{result.excluded_volume}` "
        f"{result.excluded_count:,} 件を除外した **本歌 {result.honka_count:,} 首**"
    )
    lines.append(
        "- 横断検査フィールド: `author`, `kotobagaki`, `waka_display`, `notes`（`notes` は `左注原表記` 配列を展開して評価）"
    )
    lines.append(
        "- 方針: 本レポートは確認用リストの網羅抽出（省略なし）とクレンジング仕様検討を目的としており、元データおよび変換済みデータの生成・上書きは一切行っていません。"
    )
    lines.append("")

    # Overall summary
    lines.append("## 0. 全体サマリーおよびクレンジング仕様指針（案）")
    lines.append("")
    lines.append("### 0.1 抽出件数サマリー")
    lines.append("")
    lines.append("| 監査項目 | 検出件数（出現・該当単位） | ユニーク歌数 | 備考 |")
    lines.append("| :--- | ---: | ---: | :--- |")
    lines.append(
        f"| 1. 欠字・外字記号 `■` | {len(result.missing_char_hits)} フィールド | {missing_unique_poems} 首 | "
        f"全件を岩波文庫等で照合対象 |"
    )
    lines.append(
        f"| 2. `author` 空文字 | {len(result.empty_author_rows)} 首 | {len(result.empty_author_rows)} 首 | "
        f"左注あり {sum(1 for r in result.empty_author_rows if r.has_notes)} 首を含む |"
    )
    lines.append(
        f"| 3. 校異注記 `＊` | {len(result.asterisk_hits)} フィールド | {asterisk_unique_poems} 首 | "
        f"末尾注記型・括弧併記型に分類 |"
    )
    lines.append(
        f"| 4. 二字踊り字 `＋＋` | {len(result.odoriji_hits)} 箇所（{odoriji_unique_fields} フィールド） | {odoriji_unique_poems} 首 | "
        f"うち要手動確認 {len(odoriji_manual_hits)} 箇所、`＋` 単独・異常連続 {len(result.standalone_plus_hits)} 件 |"
    )
    lines.append(
        f"| 5. 左注 `notes` | {len(result.note_rows)} 首 | {len(result.note_rows)} 首 | "
        f"300文字超: **{len(notes_over_300)} 件**（最大 {notes_max_len} 文字） |"
    )
    lines.append("")

    # Cleansing spec guidance
    lines.append("### 0.2 原表記ノイズ クレンジング仕様指針（手動確認前提）")
    lines.append("")
    lines.append(
        "本監査の結果を踏まえ、後続のクレンジング処理に向けた仕様案を整理します。**最終判断は必ず人間の原典照合を経ること**を前提とします。"
    )
    lines.append("")
    lines.append("| 対象ノイズ | クレンジング方針案 | 機械処理の可否・注意点 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(
        "| 1. 欠字・外字 `■` | 岩波文庫等の校訂本文と照合し、辞書マッピング表（歌番号＋フィールド単位）で補完。原表記は保持する。 | 自動補完不可（全件手動照合）。`#401` は `＊` 校異注記と重複するため適用順序に注意。 |"
    )
    lines.append(
        "| 2. `author` 空文字 | 原本構造（同作者連作の省略／返歌／左注付き霊夢・託宣歌／詠み人知らず相当）を人間が区分し、表示用の補完ルールを別フィールドで定義。 | 元データの `author` を機械推定で断定上書きしない。左注付き29首は釈教・神祇の霊夢・託宣歌群であり、直前歌作者の継承とは区別が必要。 |"
    )
    lines.append(
        "| 3. 校異注記 `＊` | 表示用テキストでは「末尾注記 `＊[0-9０-９]…イ`」「括弧併記 `（＊…）`」「本文中の目印 `＊`」を除去し、異文情報は必要に応じて別フィールドへ退避。 | ルールベース除去が可能だが、`#2195`（詞書内引用歌の末尾注記）、`#89`（`イニナシ` 表記）、`#153`/`#2622`（1首内に複数異文）、`#2622`/`#2741`（左注内）をテストケースに必ず含めること。 |"
    )
    lines.append(
        "| 4. 二字踊り字 `＋＋` | 漢字混じり・空白混入・語頭1文字直後（例：`中＋＋`→`中中`、`を人＋＋`→`を人人`）は直前2文字単純反復が破綻するため、ユニークパターン辞書（手動承認済み）で展開。 | **単純2文字反復の全面適用は不可**。仮名2文字でも `#167`（`またせ＋＋て`：音数上3文字反復「またせまたせて」の可能性）のように要確認例があるため、全ユニークパターンを人間確認のうえ置換辞書化することを推奨。 |"
    )
    lines.append(
        "| 5. 左注 `notes` | `notes['左注原表記']` を結合して表示用テキスト化。`#2622`・`#2741` は `＊` 校異注記を含むため、`notes` にも校異除去ルールを適用。 | 全29件とも300文字以内（最大143文字）のため、投稿文字数上限による左注単体の強制分割は不要。和歌本体・詞書と合算した文字数設計のみ検討。 |"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 1: Missing / gaiji character `■`
    # ------------------------------------------------------------------
    lines.append("## 1. 欠字・外字記号 `■`（全件一覧・岩波文庫照合用）")
    lines.append("")
    missing_by_field = Counter(h.field for h in result.missing_char_hits)
    lines.append(
        f"- 検出総数: **{len(result.missing_char_hits)} 件**（ユニーク歌数: **{missing_unique_poems} 首**）"
    )
    lines.append("")
    lines.append("| フィールド | 件数 |")
    lines.append("| :--- | ---: |")
    for field in TARGET_FIELDS:
        lines.append(f"| `{field}` | {missing_by_field[field]} |")
    lines.append(f"| **合計** | **{len(result.missing_char_hits)}** |")
    lines.append("")

    if result.missing_char_hits:
        lines.append("| 歌番号 | 巻名 | 部立 | 作者 | 該当フィールド | 全文（省略なし） |")
        lines.append("| ---: | :--- | :--- | :--- | :--- | :--- |")
        for hit in result.missing_char_hits:
            lines.append(
                f"| {hit.number} | {escape_md_cell(hit.volume)} | {escape_md_cell(hit.category)} | "
                f"{format_optional_text(hit.author)} | `{hit.field}` | {escape_md_cell(hit.full_text)} |"
            )
    else:
        lines.append("該当レコードはありません。")
    lines.append("")

    # ------------------------------------------------------------------
    # Section 2: Empty `author`
    # ------------------------------------------------------------------
    lines.append("## 2. `author` 空文字（全件一覧）")
    lines.append("")
    lines.append(
        f"- 検出総数: **{len(result.empty_author_rows)} 首**"
    )
    lines.append(
        "- 注意: 下表の区分は機械的に判定可能な表層条件による参考集計であり、元データの作者帰属を断定するものではありません（最終判断は人間が行います）。"
    )
    lines.append("")

    empty_class_counts = Counter(r.tentative_class for r in result.empty_author_rows)
    empty_sub_counts = Counter(
        (r.tentative_class, r.sub_detail) for r in result.empty_author_rows
    )
    lines.append("### 2.1 機械的仮分類サマリー（参考）")
    lines.append("")
    lines.append("| 機械的仮分類 | 件数 | 内訳・判定条件 |")
    lines.append("| :--- | ---: | :--- |")
    for cls in EMPTY_AUTHOR_CLASS_ORDER:
        cnt = empty_class_counts[cls]
        if cls == "左注あり（霊夢・託宣等）":
            detail = "`notes` に左注が存在"
        elif cls == "詞書が『返し／御返し／同し…』":
            detail = "左注なし、かつ詞書が `返し` / `かへし` / `かえし` / `御返し` / `御かへし` / `御かえし` / `同` / `同し` / `おなし` で開始"
        else:
            empty_k = empty_sub_counts[(cls, "詞書も空文字")]
            nonempty_k = empty_sub_counts[(cls, "詞書あり（上記以外）")]
            detail = f"詞書も空文字: {empty_k} 首 / 詞書あり（上記以外）: {nonempty_k} 首"
        lines.append(f"| {cls} | {cnt} | {detail} |")
    lines.append(f"| **合計** | **{len(result.empty_author_rows)}** | |")
    lines.append("")

    lines.append("### 2.2 `author` 空文字 全件一覧（省略なし）")
    lines.append("")
    lines.append(
        "※ 元データで空文字 `\"\"` の項目は `（空）` と表記しています。左注は該当全件とも143文字以下のため全文を省略なしで掲載しています。"
    )
    lines.append("")
    lines.append(
        "| 歌番号 | 部立 | 機械的仮分類 | 詞書 | 和歌（waka_display） | 左注有無・全文 | 直前歌(number-1)作者 | 直前歌(number-1)詞書 |"
    )
    lines.append("| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for row in result.empty_author_rows:
        notes_cell = (
            f"あり：{escape_md_cell(row.notes_text)}" if row.has_notes else "なし"
        )
        lines.append(
            f"| {row.number} | {escape_md_cell(row.category)} | {row.tentative_class}（{row.sub_detail}） | "
            f"{format_optional_text(row.kotobagaki)} | {format_optional_text(row.waka_display)} | "
            f"{notes_cell} | {format_optional_text(row.prev_author)} | "
            f"{format_optional_text(row.prev_kotobagaki)} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 3: Variant-note marker `＊`
    # ------------------------------------------------------------------
    lines.append("## 3. 校異注記 `＊`（全件一覧・パターン分類）")
    lines.append("")
    lines.append(
        f"- 検出総数: **{len(result.asterisk_hits)} フィールド**（ユニーク歌数: **{asterisk_unique_poems} 首**）"
    )
    lines.append("")

    ast_by_pattern = Counter(h.pattern_class for h in result.asterisk_hits)
    ast_by_field = Counter(h.field for h in result.asterisk_hits)
    ast_by_pattern_field: dict[str, Counter[str]] = defaultdict(Counter)
    for hit in result.asterisk_hits:
        ast_by_pattern_field[hit.pattern_class][hit.field] += 1

    lines.append("### 3.1 パターン分類別・フィールド別件数サマリー")
    lines.append("")
    lines.append("| パターン分類 | 件数 | フィールド別内訳 |")
    lines.append("| :--- | ---: | :--- |")
    for pat in ASTERISK_PATTERN_ORDER:
        cnt = ast_by_pattern[pat]
        breakdown = " / ".join(
            f"`{f}`: {ast_by_pattern_field[pat][f]}"
            for f in TARGET_FIELDS
            if ast_by_pattern_field[pat][f] > 0
        )
        lines.append(f"| {pat} | {cnt} | {breakdown or '—'} |")
    lines.append(f"| **合計** | **{len(result.asterisk_hits)}** | " + " / ".join(f"`{f}`: {ast_by_field[f]}" for f in TARGET_FIELDS) + " |")
    lines.append("")

    lines.append("### 3.2 校異注記 `＊` 全件一覧（省略なし）")
    lines.append("")
    lines.append("| 歌番号 | 部立 | 該当フィールド | パターン分類 | `＊`個数 | 原文（前後含め全文） |")
    lines.append("| ---: | :--- | :--- | :--- | ---: | :--- |")
    for hit in result.asterisk_hits:
        lines.append(
            f"| {hit.number} | {escape_md_cell(hit.category)} | `{hit.field}` | "
            f"{hit.pattern_class} | {hit.asterisk_count} | {escape_md_cell(hit.full_text)} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 4: Two-character odoriji `＋＋` (and standalone `＋`)
    # ------------------------------------------------------------------
    lines.append("## 4. 二字踊り字 `＋＋`（全フィールド横断・`＋` 単独チェック付き）")
    lines.append("")

    od_by_field = Counter(h.field for h in result.odoriji_hits)
    od_by_flag = Counter(h.review_flag for h in result.odoriji_hits)

    lines.append("### 4.1 出現サマリー")
    lines.append("")
    lines.append(
        f"- `＋＋` 総出現回数: **{len(result.odoriji_hits)} 箇所**（該当フィールド: {odoriji_unique_fields} 件 / ユニーク歌数: {odoriji_unique_poems} 首）"
    )
    lines.append(
        f"- **`＋` 単独および3文字以上連続（`＋＋＋` 等）の出現**: **{len(result.standalone_plus_hits)} 件**"
    )
    lines.append(
        f"- （参考）半角 `+` の出現: **{result.halfwidth_plus_count} 件**"
    )
    lines.append("")
    lines.append("| フィールド | `＋＋` 出現回数 | `＋` 単独・異常連続 |")
    lines.append("| :--- | ---: | ---: |")
    standalone_by_field = Counter(h.field for h in result.standalone_plus_hits)
    for field in TARGET_FIELDS:
        lines.append(
            f"| `{field}` | {od_by_field[field]} | {standalone_by_field[field]} |"
        )
    lines.append(
        f"| **合計** | **{len(result.odoriji_hits)}** | **{len(result.standalone_plus_hits)}** |"
    )
    lines.append("")

    if result.standalone_plus_hits:
        lines.append("#### `＋` 単独・異常連続出現一覧")
        lines.append("")
        lines.append("| 歌番号 | 部立 | 該当フィールド | 検出文字列 | 前後3文字スニペット |")
        lines.append("| ---: | :--- | :--- | :--- | :--- |")
        for sh in result.standalone_plus_hits:
            lines.append(
                f"| {sh.number} | {escape_md_cell(sh.category)} | `{sh.field}` | "
                f"{format_code_cell(sh.run_text)} | {format_code_cell(sh.snippet)} |"
            )
        lines.append("")

    # Aggregate unique patterns: prev2 + "＋＋" + next1
    pattern_groups: dict[str, list[OdorijiHit]] = defaultdict(list)
    for hit in result.odoriji_hits:
        pattern_groups[hit.pattern_key].append(hit)

    sorted_patterns = sorted(
        pattern_groups.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    manual_patterns = [
        (pat, hits) for pat, hits in sorted_patterns if hits[0].needs_manual_review
    ]

    lines.append("#### 判定区分別サマリー（`＋＋` 出現箇所）")
    lines.append("")
    lines.append("| 判定区分 | 出現箇所数 | ユニークパターン数 |")
    lines.append("| :--- | ---: | ---: |")
    flag_to_patterns: dict[str, set[str]] = defaultdict(set)
    for hit in result.odoriji_hits:
        flag_to_patterns[hit.review_flag].add(hit.pattern_key)
    for flag, count in od_by_flag.most_common():
        lines.append(f"| {flag} | {count} | {len(flag_to_patterns[flag])} |")
    lines.append(
        f"| **合計** | **{len(result.odoriji_hits)}** | **{len(pattern_groups)}** |"
    )
    lines.append("")

    # Highlight table for manual-review unique patterns
    lines.append(
        f"### 4.2 要手動確認ユニークパターン抜粋（漢字混じり・空白混入・先頭2文字未満等：{len(manual_patterns)} パターン / {len(odoriji_manual_hits)} 箇所）"
    )
    lines.append("")
    lines.append(
        "※ スペース（句切れ）はインラインコード内でそのまま表示しています。単純な直前2文字反復では誤展開（例：`中＋＋`→` 中 中`、`を人＋＋`→`を人を人`）となるケースが含まれます。"
    )
    lines.append("")
    lines.append(
        "| パターン（直前2文字＋`＋＋`＋直後1文字） | 出現回数 | 直前2文字 | 機械展開案（直前2文字反復） | 判定区分 | 該当歌番号 |"
    )
    lines.append("| :--- | ---: | :--- | :--- | :--- | :--- |")
    for pat, hits in manual_patterns:
        rep = hits[0]
        naive_pat_exp = f"{rep.prev2}{rep.prev2}{rep.next1}"
        poem_nums = ", ".join(str(h.number) for h in hits)
        lines.append(
            f"| {format_code_cell(pat)} | {len(hits)} | {format_code_cell(rep.prev2)} | "
            f"{format_code_cell(naive_pat_exp)} | {rep.review_flag} | {poem_nums} |"
        )
    lines.append("")

    # Full unique pattern table
    lines.append(
        f"### 4.3 ユニークパターン全件一覧（「直前2文字＋`＋＋`＋直後1文字」・全 {len(sorted_patterns)} パターン）"
    )
    lines.append("")
    lines.append(
        "| パターン（直前2文字＋`＋＋`＋直後1文字） | 出現回数 | 直前2文字 | 機械展開案（直前2文字反復） | 判定区分 | 該当歌番号 |"
    )
    lines.append("| :--- | ---: | :--- | :--- | :--- | :--- |")
    for pat, hits in sorted_patterns:
        rep = hits[0]
        naive_pat_exp = f"{rep.prev2}{rep.prev2}{rep.next1}"
        poem_nums = ", ".join(str(h.number) for h in hits)
        lines.append(
            f"| {format_code_cell(pat)} | {len(hits)} | {format_code_cell(rep.prev2)} | "
            f"{format_code_cell(naive_pat_exp)} | {rep.review_flag} | {poem_nums} |"
        )
    lines.append("")

    # All occurrences table
    lines.append(
        f"### 4.4 `＋＋` 全出現箇所一覧（全 {len(result.odoriji_hits)} 箇所・省略なし）"
    )
    lines.append("")
    lines.append(
        "| No. | 歌番号 | 部立 | 該当フィールド | 前後3文字スニペット | 直前2文字 | 機械展開案（直前2文字反復） | 判定区分 |"
    )
    lines.append("| ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |")
    for idx, hit in enumerate(result.odoriji_hits, start=1):
        lines.append(
            f"| {idx} | {hit.number} | {escape_md_cell(hit.category)} | `{hit.field}` | "
            f"{format_code_cell(hit.snippet)} | {format_code_cell(hit.prev2)} | "
            f"{format_code_cell(hit.expanded_snippet)} | {hit.review_flag} |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # Section 5: Left notes `notes`
    # ------------------------------------------------------------------
    lines.append("## 5. 左注 `notes`（全件一覧）")
    lines.append("")
    notes_with_ast = [n for n in result.note_rows if n.has_asterisk]
    notes_with_pp = [n for n in result.note_rows if n.has_double_plus]
    notes_with_sq = [n for n in result.note_rows if n.has_missing_char]

    lines.append("### 5.1 左注サマリー")
    lines.append("")
    lines.append(f"- 総件数: **{len(result.note_rows)} 件**")
    lines.append(
        f"- 文字数（`len()`）統計: 最小 **{notes_min_len} 文字** / 最大 **{notes_max_len} 文字** / 平均 **{notes_avg_len:.1f} 文字**"
    )
    if notes_over_300:
        over_nums = ", ".join(str(n.number) for n in notes_over_300)
        lines.append(
            f"- **300文字を超える左注の有無**: **あり（{len(notes_over_300)} 件：歌番号 {over_nums}）**"
        )
    else:
        lines.append(
            f"- **300文字を超える左注の有無**: **なし（0 件、最大 {notes_max_len} 文字）**"
        )
    lines.append(
        f"- ノイズ混入件数: `＊` 混入 **{len(notes_with_ast)} 件**"
        + (
            f"（歌番号: {', '.join(str(n.number) for n in notes_with_ast)}）"
            if notes_with_ast
            else ""
        )
        + f" / `＋＋` 混入 **{len(notes_with_pp)} 件** / `■` 混入 **{len(notes_with_sq)} 件**"
    )
    lines.append("")

    lines.append("### 5.2 左注 `notes` 全件一覧（省略なし）")
    lines.append("")
    lines.append(
        "| 歌番号 | 部立 | 作者 | 文字数(`len`) | `＊`混入 | `＋＋`混入 | `■`混入 | 300文字超 | 左注原表記（全文） |"
    )
    lines.append("| ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |")
    for row in result.note_rows:
        lines.append(
            f"| {row.number} | {escape_md_cell(row.category)} | {format_optional_text(row.author)} | "
            f"{row.char_len} | {bool_mark(row.has_asterisk)} | {bool_mark(row.has_double_plus)} | "
            f"{bool_mark(row.has_missing_char)} | {bool_mark(row.exceeds_300)} | "
            f"{escape_md_cell(row.full_text)} |"
        )
    lines.append("")

    return "\n".join(lines)


def write_report(output_path: Path, content: str) -> None:
    """Write Markdown report to disk with error handling."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise AuditError(f"レポート出力に失敗しました ({output_path}): {exc}") from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    repo_root = Path(__file__).resolve().parent.parent
    default_input = repo_root / "data" / "gyokuyoshu.json"
    default_output = Path.home() / "agy_gyokuyoshu_noise_audit.md"

    parser = argparse.ArgumentParser(
        description=(
            "玉葉和歌集 本歌2,800首（別巻除外）の原表記ノイズを監査し、"
            "Markdown レポートを生成します（入力データは読み取り専用）。"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=f"入力 JSON パス（デフォルト: {default_input}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"出力 Markdown レポートパス（デフォルト: {default_output}）",
    )
    parser.add_argument(
        "--exclude-volume",
        type=str,
        default=EXCLUDED_VOLUME_DEFAULT,
        help=f"除外する巻名（デフォルト: {EXCLUDED_VOLUME_DEFAULT}）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    input_path: Path = args.input.expanduser().resolve()
    output_path: Path = args.output.expanduser()

    try:
        records = load_records(input_path)
        result = run_audit(
            records=records,
            input_path=input_path,
            excluded_volume=args.exclude_volume,
        )
        markdown = render_markdown_report(result)
        write_report(output_path, markdown)
    except AuditError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[ERROR] 予期しないエラーが発生しました: {exc}", file=sys.stderr)
        return 2

    size_bytes = output_path.stat().st_size
    print(f"Input: {input_path} (total={result.total_records}, honka={result.honka_count}, excluded={result.excluded_count})")
    print(
        "Counts: "
        f"■={len(result.missing_char_hits)}, "
        f"author_empty={len(result.empty_author_rows)}, "
        f"＊={len(result.asterisk_hits)}, "
        f"＋＋={len(result.odoriji_hits)} (standalone_＋={len(result.standalone_plus_hits)}), "
        f"notes={len(result.note_rows)} (over_300={sum(1 for n in result.note_rows if n.exceeds_300)})"
    )
    print(f"Report written: {output_path} ({size_bytes:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
