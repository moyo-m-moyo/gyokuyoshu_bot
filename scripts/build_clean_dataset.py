#!/usr/bin/env python3
"""Deterministic build pipeline for `data/gyokuyoshu_clean.json`.

Reads read-only NIJL master data (`data/gyokuyoshu.json`) together with
repository-tracked static cleansing definitions (`data/cleansing_overrides.json`,
`data/volume_boundaries.json`, `data/threads.json`), executes all cleansing and
structuring rules, verifies all invariants, writes `data/gyokuyoshu_clean.json`,
and emits a comprehensive Markdown build report.

Does NOT depend on `data/reference/` (which is `.gitignore`d).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cleansing_rules import (  # noqa: E402
    BLUESKY_MAX_CHARS,
    DEFAULT_CLEAN_OUTPUT_PATH,
    DEFAULT_NIJL_PATH,
    DEFAULT_OVERRIDES_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_THREADS_PATH,
    DEFAULT_VOLUME_BOUNDARIES_PATH,
    EXCLUDED_VOLUME,
    EXPECTED_AUTHOR_INHERITED_COUNT,
    EXPECTED_EMPTY_AUTHOR_KEEP_COUNT,
    EXPECTED_HONKA_COUNT,
    EXPECTED_NOTES_COUNT,
    EXPECTED_SELECTABLE_COUNT,
    EXPECTED_THREAD_COUNT,
    EXPECTED_VOLUME_BOUNDARY_COUNT,
    FORBIDDEN_CLEAN_CHARS,
    ChangeRecord,
    CleanPoemRecord,
    CleansingError,
    CleansingOverrides,
    ThreadDefinition,
    VolumeBoundaryCorrection,
    apply_gaiji_replacements,
    build_thread_lookup,
    expand_odoriji,
    extract_raw_notes_text,
    format_bluesky_note_reply,
    format_bluesky_post,
    load_cleansing_overrides,
    load_raw_nijl_records,
    load_threads_config,
    load_volume_boundaries,
    strip_variant_notes,
)


@dataclass(frozen=True)
class ValidationCheck:
    """Result of a single dataset invariant assertion."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PostLengthEntry:
    """Formatted Bluesky post length diagnostics for one poem."""

    number: int
    volume: str
    category: str
    author: str
    kotobagaki_len: int
    waka_len: int
    post_len: int
    post_text: str


@dataclass(frozen=True)
class BuildResult:
    """Complete deterministic output of the dataset build pipeline."""

    records: tuple[CleanPoemRecord, ...]
    raw_total_count: int
    excluded_bekkan_count: int
    changes: tuple[ChangeRecord, ...]
    validations: tuple[ValidationCheck, ...]
    longest_posts: tuple[PostLengthEntry, ...]
    longest_notes: tuple[tuple[int, int, str], ...]
    volume_summary: tuple[tuple[str, str, int, int, int], ...]
    threads: tuple[ThreadDefinition, ...]
    volume_boundaries: dict[int, VolumeBoundaryCorrection]


def build_clean_records(
    raw_records: Sequence[Mapping[str, Any]],
    overrides: CleansingOverrides,
    volume_boundaries: Mapping[int, VolumeBoundaryCorrection],
    threads: Sequence[ThreadDefinition],
    *,
    strict_full_dataset: bool = True,
) -> BuildResult:
    """Run the full deterministic cleansing and structuring pipeline in memory."""
    honka_raw: list[Mapping[str, Any]] = []
    excluded_count = 0
    for rec in raw_records:
        if rec.get("volume") == EXCLUDED_VOLUME:
            excluded_count += 1
        else:
            honka_raw.append(rec)

    honka_raw.sort(key=lambda r: int(r["number"]))

    if strict_full_dataset and len(honka_raw) != EXPECTED_HONKA_COUNT:
        raise CleansingError(
            f"本編歌数が期待値と一致しません: expected={EXPECTED_HONKA_COUNT}, actual={len(honka_raw)}"
        )

    thread_lookup = build_thread_lookup(threads)
    applied_boundary_nums: set[int] = set()
    applied_gaiji_keys: set[tuple[int, str]] = set()
    changes: list[ChangeRecord] = []
    clean_records: list[CleanPoemRecord] = []
    last_non_empty_author = ""

    for raw in honka_raw:
        number = int(raw["number"])
        rec_id = str(raw.get("id") or "")
        number_raw = str(raw.get("number_raw") or f"{number:05d}")
        raw_volume = str(raw.get("volume") or "").strip()
        raw_category = str(raw.get("category") or "").strip()
        raw_author = str(raw.get("author") or "")
        raw_kotobagaki = str(raw.get("kotobagaki") or "")
        raw_waka_display = str(raw.get("waka_display") or "")
        raw_notes_text = extract_raw_notes_text(raw.get("notes"))
        source_url = str(raw.get("source_url") or "")

        # 1. Volume / category boundary correction
        volume = raw_volume
        category = raw_category
        volume_corrected = False
        if number in volume_boundaries:
            corr = volume_boundaries[number]
            if raw_volume != corr.before_volume or raw_category != corr.before_category:
                raise CleansingError(
                    f"巻境界補正の前提不整合 (#{number}): "
                    f"raw=({raw_volume}, {raw_category}), "
                    f"expected_before=({corr.before_volume}, {corr.before_category})"
                )
            volume = corr.volume
            category = corr.category
            volume_corrected = True
            applied_boundary_nums.add(number)
            changes.append(
                ChangeRecord(
                    category="volume_boundary",
                    number=number,
                    field="volume/category",
                    before=f"{raw_volume} / {raw_category}",
                    after=f"{volume} / {category}",
                    detail="日文研・岩波文庫準拠の巻境界補正",
                )
            )

        # 2-4. Text cleansing per field: variant notes (`＊`) -> gaiji (`■`) -> odoriji (`＋＋`)
        cleaned_fields: dict[str, str] = {}
        raw_field_map: tuple[tuple[str, str], ...] = (
            ("author", raw_author),
            ("kotobagaki", raw_kotobagaki),
            ("waka_display", raw_waka_display),
        )
        for field_name, raw_text in raw_field_map:
            step1 = strip_variant_notes(raw_text)
            if "＊" in raw_text:
                changes.append(
                    ChangeRecord(
                        category="asterisk",
                        number=number,
                        field=field_name,
                        before=raw_text,
                        after=step1,
                        detail="校異注記・位置マーカー除去",
                    )
                )

            gaiji_rules = overrides.gaiji_for(number, field_name)
            step2 = apply_gaiji_replacements(step1, number, field_name, gaiji_rules)
            if gaiji_rules:
                applied_gaiji_keys.add((number, field_name))
                changes.append(
                    ChangeRecord(
                        category="gaiji",
                        number=number,
                        field=field_name,
                        before=step1,
                        after=step2,
                        detail=", ".join(f"{r.before}→{r.after}" for r in gaiji_rules),
                    )
                )

            odoriji_overrides = overrides.odoriji_for(number, field_name)
            step3 = expand_odoriji(step2, number, field_name, odoriji_overrides)
            if "＋＋" in step2:
                detail = (
                    "明示オーバーライド適用"
                    if odoriji_overrides
                    else "規則展開（漢字々/漢字+仮名/仮名2文字）"
                )
                changes.append(
                    ChangeRecord(
                        category="odoriji",
                        number=number,
                        field=field_name,
                        before=step2,
                        after=step3,
                        detail=detail,
                    )
                )

            cleaned_fields[field_name] = step3

        # Clean left notes (`notes_text`)
        notes_text: str | None = None
        if raw_notes_text is not None:
            n_step1 = strip_variant_notes(raw_notes_text)
            if "＊" in raw_notes_text:
                changes.append(
                    ChangeRecord(
                        category="asterisk",
                        number=number,
                        field="notes_text",
                        before=raw_notes_text,
                        after=n_step1,
                        detail="左注内校異注記除去",
                    )
                )
            n_gaiji = overrides.gaiji_for(number, "notes")
            n_step2 = apply_gaiji_replacements(n_step1, number, "notes", n_gaiji)
            n_step3 = expand_odoriji(n_step2, number, "notes")
            notes_text = n_step3

        # 5. Author empty resolution
        cleaned_author = cleaned_fields["author"]
        author_inherited = False
        if cleaned_author:
            resolved_author = cleaned_author
            last_non_empty_author = cleaned_author
        elif notes_text is not None or number in overrides.author_empty_keep_explicit:
            resolved_author = ""
            reason = (
                "左注保有歌（霊夢・託宣歌）"
                if notes_text is not None
                else "明示空欄維持（author_empty_keep_explicit）"
            )
            changes.append(
                ChangeRecord(
                    category="author_keep_empty",
                    number=number,
                    field="author",
                    before="",
                    after="",
                    detail=reason,
                )
            )
        else:
            if not last_non_empty_author:
                raise CleansingError(
                    f"歌番号 #{number} の作者継承元（直前の非空欄作者）が存在しません"
                )
            resolved_author = last_non_empty_author
            author_inherited = True
            src_label = (
                "区分C確定（岩波文庫確認済）"
                if number in overrides.author_empty_inherit_c_confirmed
                else "区分A（直前非空欄作者継承）"
            )
            changes.append(
                ChangeRecord(
                    category="author_inherit",
                    number=number,
                    field="author",
                    before="",
                    after=resolved_author,
                    detail=src_label,
                )
            )

        # 6. Thread metadata attachment
        if number in thread_lookup:
            tid, role, reply_to, reply_children, is_selectable = thread_lookup[number]
        else:
            tid = None
            role = None
            reply_to = None
            reply_children = ()
            is_selectable = True

        clean_records.append(
            CleanPoemRecord(
                id=rec_id,
                number=number,
                number_raw=number_raw,
                volume=volume,
                category=category,
                volume_corrected=volume_corrected,
                author=resolved_author,
                author_inherited=author_inherited,
                kotobagaki=cleaned_fields["kotobagaki"],
                waka_display=cleaned_fields["waka_display"],
                notes_text=notes_text,
                source_url=source_url,
                thread_id=tid,
                thread_role=role,
                reply_to=reply_to,
                reply_children=reply_children,
                is_selectable=is_selectable,
            )
        )

    # Check unused boundary corrections or gaiji rules in strict full-dataset mode
    if strict_full_dataset:
        unused_boundaries = sorted(set(volume_boundaries.keys()) - applied_boundary_nums)
        if unused_boundaries:
            raise CleansingError(
                f"未適用の巻境界補正定義があります: {unused_boundaries}"
            )
        expected_gaiji_keys = {(r.number, r.field) for r in overrides.gaiji_rules}
        unused_gaiji = sorted(expected_gaiji_keys - applied_gaiji_keys)
        if unused_gaiji:
            raise CleansingError(f"未適用の欠字補完ルールがあります: {unused_gaiji}")

    records_tuple = tuple(clean_records)
    validations, longest_posts, longest_notes, volume_summary = validate_clean_dataset(
        records=records_tuple,
        overrides=overrides,
        volume_boundaries=volume_boundaries,
        threads=threads,
        strict_full_dataset=strict_full_dataset,
    )

    failed = [v for v in validations if not v.passed]
    if failed:
        msg = "; ".join(f"{v.name}: {v.detail}" for v in failed)
        raise CleansingError(f"データセット検証アサーションに失敗しました: {msg}")

    return BuildResult(
        records=records_tuple,
        raw_total_count=len(raw_records),
        excluded_bekkan_count=excluded_count,
        changes=tuple(changes),
        validations=tuple(validations),
        longest_posts=tuple(longest_posts),
        longest_notes=tuple(longest_notes),
        volume_summary=tuple(volume_summary),
        threads=tuple(threads),
        volume_boundaries=dict(volume_boundaries),
    )


def validate_clean_dataset(
    records: Sequence[CleanPoemRecord],
    overrides: CleansingOverrides,
    volume_boundaries: Mapping[int, VolumeBoundaryCorrection],
    threads: Sequence[ThreadDefinition],
    *,
    strict_full_dataset: bool = True,
) -> tuple[
    list[ValidationCheck],
    list[PostLengthEntry],
    list[tuple[int, int, str]],
    list[tuple[str, str, int, int, int]],
]:
    """Verify all mandatory dataset assertions and compute diagnostic summaries."""
    checks: list[ValidationCheck] = []
    by_number: dict[int, CleanPoemRecord] = {r.number: r for r in records}

    # 1. Total count & contiguous 1..2800 numbering
    numbers = [r.number for r in records]
    dup_nums = sorted(n for n, c in Counter(numbers).items() if c > 1)
    if strict_full_dataset:
        expected_nums = list(range(1, EXPECTED_HONKA_COUNT + 1))
        missing_nums = sorted(set(expected_nums) - set(numbers))
        ok_count = (
            len(records) == EXPECTED_HONKA_COUNT
            and not dup_nums
            and not missing_nums
            and numbers == expected_nums
        )
        checks.append(
            ValidationCheck(
                name="総歌数・歌番号連番（#1〜#2800）",
                passed=ok_count,
                detail=(
                    f"総数={len(records)}, 欠番={len(missing_nums)}件, "
                    f"重複={len(dup_nums)}件"
                ),
            )
        )
    else:
        checks.append(
            ValidationCheck(
                name="歌番号重複チェック（部分データ）",
                passed=(not dup_nums),
                detail=f"総数={len(records)}, 重複={len(dup_nums)}件",
            )
        )

    # 2. Zero forbidden characters (`■`, `＊`, `＋`) across all cleaned fields
    forbidden_hits: list[str] = []
    for rec in records:
        field_vals = (
            ("author", rec.author),
            ("kotobagaki", rec.kotobagaki),
            ("waka_display", rec.waka_display),
            ("notes_text", rec.notes_text or ""),
        )
        for fname, val in field_vals:
            for ch in FORBIDDEN_CLEAN_CHARS:
                if ch in val:
                    forbidden_hits.append(f"#{rec.number}.{fname}({ch})")
    checks.append(
        ValidationCheck(
            name="禁則記号（■・＊・＋）残存ゼロ",
            passed=(len(forbidden_hits) == 0),
            detail=(
                "全フィールド残存0件"
                if not forbidden_hits
                else f"残存 {len(forbidden_hits)} 件: {', '.join(forbidden_hits[:5])}"
            ),
        )
    )

    # 2b. Five-clause integrity on waka_display
    non_5_clauses = [r.number for r in records if len(r.waka_display.split()) != 5]
    if strict_full_dataset:
        checks.append(
            ValidationCheck(
                name="和歌5句構成整合性",
                passed=(len(non_5_clauses) == 0),
                detail=(
                    "全2,800首が5句構成"
                    if not non_5_clauses
                    else f"5句以外 {len(non_5_clauses)} 件: {non_5_clauses[:5]}"
                ),
            )
        )

    # 3. Volume boundary corrections
    boundary_mismatches: list[str] = []
    for num, corr in sorted(volume_boundaries.items()):
        rec = by_number.get(num)
        if rec is None:
            if strict_full_dataset:
                boundary_mismatches.append(f"#{num}:missing")
            continue
        if (
            rec.volume != corr.volume
            or rec.category != corr.category
            or not rec.volume_corrected
        ):
            boundary_mismatches.append(
                f"#{num}:got({rec.volume},{rec.category})"
            )
    corrected_count = sum(1 for r in records if r.volume_corrected)
    ok_boundaries = not boundary_mismatches and (
        not strict_full_dataset or corrected_count == EXPECTED_VOLUME_BOUNDARY_COUNT
    )
    checks.append(
        ValidationCheck(
            name="巻・部立境界補正（19首）",
            passed=ok_boundaries,
            detail=(
                f"補正済={corrected_count}首, 不一致={len(boundary_mismatches)}件"
            ),
        )
    )

    # 4. Empty author & inherited author counts
    empty_authors = [r.number for r in records if r.author == ""]
    inherited_authors = [r.number for r in records if r.author_inherited]
    notes_records = [r for r in records if r.notes_text is not None]
    if strict_full_dataset:
        missing_c_confirmed = sorted(
            overrides.author_empty_inherit_c_confirmed - set(inherited_authors)
        )
        ok_authors = (
            len(empty_authors) == EXPECTED_EMPTY_AUTHOR_KEEP_COUNT
            and len(inherited_authors) == EXPECTED_AUTHOR_INHERITED_COUNT
            and len(notes_records) == EXPECTED_NOTES_COUNT
            and not missing_c_confirmed
        )
        checks.append(
            ValidationCheck(
                name="author空欄維持（33首）・継承（71首）・左注（29首）",
                passed=ok_authors,
                detail=(
                    f"空欄維持={len(empty_authors)}首, 継承={len(inherited_authors)}首, "
                    f"左注={len(notes_records)}首, 区分C漏れ={len(missing_c_confirmed)}件"
                ),
            )
        )

    # 5. Thread structure, selectable count, notes conflict, and volume-crossing checks
    root_records = [r for r in records if r.thread_role == "root"]
    reply_records = [r for r in records if r.thread_role == "reply"]
    selectable_records = [r for r in records if r.is_selectable]
    notes_thread_conflicts = [
        r.number for r in records if r.thread_id is not None and r.notes_text is not None
    ]
    volume_crossing_threads: list[str] = []
    thread_link_errors: list[str] = []

    for th in threads:
        th_recs = [by_number[p] for p in th.poems if p in by_number]
        if len(th_recs) != len(th.poems):
            if strict_full_dataset:
                thread_link_errors.append(f"{th.thread_id}:missing_poem")
            continue
        vol_cats = {(r.volume, r.category) for r in th_recs}
        if len(vol_cats) > 1 or (th.volume, th.category) not in vol_cats:
            volume_crossing_threads.append(th.thread_id)
        for pos, r in enumerate(th_recs):
            expected_role = "root" if pos == 0 else "reply"
            expected_reply_to = None if pos == 0 else th.poems[pos - 1]
            expected_children = (
                (th.poems[pos + 1],) if pos + 1 < len(th.poems) else ()
            )
            if (
                r.thread_id != th.thread_id
                or r.thread_role != expected_role
                or r.reply_to != expected_reply_to
                or r.reply_children != expected_children
                or r.is_selectable != (pos == 0)
            ):
                thread_link_errors.append(f"{th.thread_id}:#{r.number}")

    if strict_full_dataset:
        ok_threads = (
            len(root_records) == EXPECTED_THREAD_COUNT
            and len(reply_records) == EXPECTED_THREAD_COUNT
            and len(selectable_records) == EXPECTED_SELECTABLE_COUNT
            and len(notes_thread_conflicts) == 0
            and len(volume_crossing_threads) == 0
            and len(thread_link_errors) == 0
        )
        checks.append(
            ValidationCheck(
                name="贈答歌スレッド（68ペア）・抽選対象（2,732首）・競合/巻跨ぎゼロ",
                passed=ok_threads,
                detail=(
                    f"root={len(root_records)}首, reply={len(reply_records)}首, "
                    f"is_selectable={len(selectable_records)}首, "
                    f"左注競合={len(notes_thread_conflicts)}件, "
                    f"巻跨ぎ={len(volume_crossing_threads)}件"
                ),
            )
        )
    else:
        ok_threads = (
            len(notes_thread_conflicts) == 0
            and len(volume_crossing_threads) == 0
            and len(thread_link_errors) == 0
        )
        checks.append(
            ValidationCheck(
                name="スレッド整合性（部分データ）",
                passed=ok_threads,
                detail=(
                    f"root={len(root_records)}, reply={len(reply_records)}, "
                    f"左注競合={len(notes_thread_conflicts)}, 巻跨ぎ={len(volume_crossing_threads)}"
                ),
            )
        )

    # 6. Bluesky 300-character constraint across all poems and all left-note replies
    post_entries: list[PostLengthEntry] = []
    for rec in records:
        post_text = format_bluesky_post(rec)
        post_entries.append(
            PostLengthEntry(
                number=rec.number,
                volume=rec.volume,
                category=rec.category,
                author=rec.author,
                kotobagaki_len=len(rec.kotobagaki),
                waka_len=len(rec.waka_display),
                post_len=len(post_text),
                post_text=post_text,
            )
        )
    post_entries.sort(key=lambda e: (-e.post_len, e.number))
    over_300_posts = [e for e in post_entries if e.post_len > BLUESKY_MAX_CHARS]

    note_lengths: list[tuple[int, int, str]] = []
    for rec in notes_records:
        assert rec.notes_text is not None
        reply_text = format_bluesky_note_reply(rec.notes_text)
        note_lengths.append((len(reply_text), rec.number, reply_text))
    note_lengths.sort(key=lambda t: (-t[0], t[1]))
    over_300_notes = [t for t in note_lengths if t[0] > BLUESKY_MAX_CHARS]

    max_post_len = post_entries[0].post_len if post_entries else 0
    max_post_num = post_entries[0].number if post_entries else 0
    max_note_len = note_lengths[0][0] if note_lengths else 0
    max_note_num = note_lengths[0][1] if note_lengths else 0
    checks.append(
        ValidationCheck(
            name="Bluesky 300文字制限（全歌・全左注リプライ）",
            passed=(len(over_300_posts) == 0 and len(over_300_notes) == 0),
            detail=(
                f"300文字超: 和歌={len(over_300_posts)}件 / 左注={len(over_300_notes)}件 "
                f"（最長和歌: #{max_post_num} {max_post_len}文字 / 最長左注リプライ: #{max_note_num} {max_note_len}文字）"
            ),
        )
    )

    # Volume summary in sequential order
    vol_groups: list[tuple[str, str, list[int]]] = []
    for rec in records:
        if (
            not vol_groups
            or vol_groups[-1][0] != rec.volume
            or vol_groups[-1][1] != rec.category
        ):
            vol_groups.append((rec.volume, rec.category, [rec.number]))
        else:
            vol_groups[-1][2].append(rec.number)
    volume_summary = [
        (vol, cat, len(nums), min(nums), max(nums)) for vol, cat, nums in vol_groups
    ]

    return checks, post_entries[:10], note_lengths[:5], volume_summary


def write_clean_dataset(
    records: Sequence[CleanPoemRecord],
    output_path: Path = DEFAULT_CLEAN_OUTPUT_PATH,
) -> tuple[Path, int, str]:
    """Atomically write `gyokuyoshu_clean.json` and return `(path, size_bytes, sha256)`."""
    payload = [rec.to_dict() for rec in records]
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    encoded = serialized.encode("utf-8")
    sha256_hex = hashlib.sha256(encoded).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        tmp_path.write_bytes(encoded)
        tmp_path.replace(output_path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise CleansingError(
            f"クレンジング済みJSONの書き込みに失敗しました ({output_path}): {exc}"
        ) from exc

    return output_path, len(encoded), sha256_hex


def _escape_md(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", "<br>")
        .replace("\n", "<br>")
        .replace("\r", "<br>")
    )


def render_build_report(
    result: BuildResult,
    *,
    nijl_path: Path,
    overrides_path: Path,
    volume_boundaries_path: Path,
    threads_path: Path,
    output_path: Path,
    output_size_bytes: int,
    output_sha256: str,
) -> str:
    """Render the comprehensive Markdown build & verification report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    change_counts = Counter(c.category for c in result.changes)

    lines: list[str] = []
    lines.append("# 玉葉和歌集 クレンジング済みマスターデータ ビルド検証レポート")
    lines.append("")
    lines.append(f"- 生成日時: {generated_at}")
    lines.append(f"- 入力マスター（読み取り専用・未改変）: `{nijl_path}`（全 {result.raw_total_count:,} 件、うち別巻除外 {result.excluded_bekkan_count:,} 件）")
    lines.append(f"- 静的定義ファイル（`data/reference/` 非依存）:")
    lines.append(f"  - `{overrides_path}`")
    lines.append(f"  - `{volume_boundaries_path}`")
    lines.append(f"  - `{threads_path}`")
    lines.append(f"- 出力マスター: `{output_path}`（{output_size_bytes:,} bytes / SHA-256: `{output_sha256}`）")
    lines.append("")

    # 1. Build overview
    lines.append("## 1. ビルド結果サマリー")
    lines.append("")
    lines.append("| 項目 | 件数 | 備考 |")
    lines.append("| :--- | ---: | :--- |")
    lines.append(f"| 本編出力歌数 | {len(result.records):,} 首 | `#1`〜`#2800`（別巻 `{result.excluded_bekkan_count}` 首除外） |")
    lines.append(f"| 巻・部立境界補正 | {change_counts['volume_boundary']:,} 首 | 全19境界を日文研・岩波文庫準拠へ補正 |")
    lines.append(f"| 校異注記（`＊`）除去 | {change_counts['asterisk']:,} フィールド | 58首（`#2622` は和歌・左注の2フィールド） |")
    lines.append(f"| 欠字（`■`）補完 | {change_counts['gaiji']:,} フィールド | 7首・5種（岩波文庫確認済） |")
    lines.append(f"| 二字踊り字（`＋＋`）展開 | {change_counts['odoriji']:,} フィールド | 全135箇所（和歌114＋詞書21）を展開 |")
    lines.append(f"| `author` 空欄維持 | {change_counts['author_keep_empty']:,} 首 | 左注保有29首＋明示維持4首（`#1391,#2338,#2465,#2784`） |")
    lines.append(f"| `author` 直前作者継承 | {change_counts['author_inherit']:,} 首 | 区分A 63首＋区分C確定 8首（`author_inherited: true`） |")
    lines.append(f"| 左注（`notes_text`） | {sum(1 for r in result.records if r.notes_text is not None):,} 首 | `#2622`, `#2741` の校異除去済 |")
    lines.append(f"| 贈答歌スレッド（区分1） | {len(result.threads):,} ペア | `T01`〜`T68`（親68首＋子68首、抽選対象 `2,732` 首） |")
    lines.append("")

    # 2. All assertions summary
    lines.append("## 2. 全アサーション検証サマリー")
    lines.append("")
    lines.append("| 検証項目 | 結果 | 詳細 |")
    lines.append("| :--- | :---: | :--- |")
    for chk in result.validations:
        badge = "PASS" if chk.passed else "FAIL"
        lines.append(f"| {chk.name} | **{badge}** | {_escape_md(chk.detail)} |")
    lines.append("")

    # 3. Representative Diffs
    lines.append("## 3. 変換前後の代表Diff一覧")
    lines.append("")

    # 3.1 Asterisk diffs
    ast_featured_nums = (89, 153, 291, 401, 1997, 2195, 2267, 2622, 2741, 2769, 2780)
    ast_changes = [
        c for c in result.changes if c.category == "asterisk" and c.number in ast_featured_nums
    ]
    lines.append("### 3.1 校異注記（`＊`）除去 代表エッジケース")
    lines.append("")
    lines.append("| 歌番号 | フィールド | 変換前（NIJL原文） | 変換後（クレンジング済） |")
    lines.append("| ---: | :--- | :--- | :--- |")
    for ch in ast_changes:
        lines.append(
            f"| #{ch.number} | `{ch.field}` | {_escape_md(ch.before)} | {_escape_md(ch.after)} |"
        )
    lines.append("")

    # 3.2 Gaiji diffs (all 7)
    gaiji_changes = [c for c in result.changes if c.category == "gaiji"]
    lines.append("### 3.2 欠字（`■`）補完 全7件")
    lines.append("")
    lines.append("| 歌番号 | フィールド | 補完ルール | 変換前（`＊`除去後） | 変換後 |")
    lines.append("| ---: | :--- | :--- | :--- | :--- |")
    for ch in gaiji_changes:
        lines.append(
            f"| #{ch.number} | `{ch.field}` | `{_escape_md(ch.detail)}` | {_escape_md(ch.before)} | {_escape_md(ch.after)} |"
        )
    lines.append("")

    # 3.3 Odoriji diffs (representative edge cases across all rules)
    od_featured = (
        (16, "waka_display"),
        (47, "waka_display"),
        (113, "waka_display"),
        (122, "waka_display"),
        (167, "waka_display"),
        (268, "waka_display"),
        (291, "waka_display"),
        (328, "kotobagaki"),
        (604, "waka_display"),
        (812, "waka_display"),
        (847, "waka_display"),
        (1316, "waka_display"),
        (1319, "waka_display"),
        (1516, "kotobagaki"),
        (1567, "kotobagaki"),
        (1757, "waka_display"),
        (2267, "kotobagaki"),
        (2267, "waka_display"),
        (2342, "waka_display"),
        (2375, "kotobagaki"),
        (2784, "waka_display"),
    )
    od_by_key = {
        (c.number, c.field): c for c in result.changes if c.category == "odoriji"
    }
    lines.append("### 3.3 二字踊り字（`＋＋`）展開 代表エッジケース")
    lines.append("")
    lines.append("| 歌番号 | フィールド | 種別 | 変換前 | 変換後 |")
    lines.append("| ---: | :--- | :--- | :--- | :--- |")
    for key in od_featured:
        ch = od_by_key.get(key)
        if ch is not None:
            lines.append(
                f"| #{ch.number} | `{ch.field}` | {_escape_md(ch.detail)} | {_escape_md(ch.before)} | {_escape_md(ch.after)} |"
            )
    lines.append("")

    # 3.4 Author empty resolution diffs
    auth_featured = (1104, 1391, 1522, 1523, 1587, 2099, 2100, 2338, 2350, 2465, 2489, 2622, 2631, 2635, 2659, 2660, 2741, 2784)
    auth_changes = [
        c
        for c in result.changes
        if c.category in ("author_keep_empty", "author_inherit")
        and c.number in auth_featured
    ]
    lines.append("### 3.4 `author` 空欄解決（空欄維持・連続継承・区分C確定）代表例")
    lines.append("")
    lines.append("| 歌番号 | 判定 | 変換前 | 変換後 | 根拠 |")
    lines.append("| ---: | :--- | :--- | :--- | :--- |")
    for ch in auth_changes:
        kind = "空欄維持" if ch.category == "author_keep_empty" else "直前作者継承"
        after_disp = "（空欄維持）" if ch.after == "" else _escape_md(ch.after)
        lines.append(
            f"| #{ch.number} | {kind} | `\"\"` | {after_disp} | {_escape_md(ch.detail)} |"
        )
    lines.append("")

    # 3.5 Volume boundary diffs (all 19)
    vol_changes = [c for c in result.changes if c.category == "volume_boundary"]
    lines.append("### 3.5 巻・部立境界補正 全19首")
    lines.append("")
    lines.append("| 歌番号 | 変換前（NIJL元データ） | 変換後（日文研・岩波文庫準拠） | 備考 |")
    lines.append("| ---: | :--- | :--- | :--- |")
    for ch in vol_changes:
        note = "T25 (`#1608→#1609`) の巻跨ぎ解消" if ch.number == 1609 else "巻末1首の本来の巻へ復帰"
        lines.append(
            f"| #{ch.number} | {_escape_md(ch.before)} | {_escape_md(ch.after)} | {note} |"
        )
    lines.append("")

    # 4. Volume summary after correction
    lines.append("## 4. 補正後の全20巻・部立構成サマリー")
    lines.append("")
    lines.append("| 巻名 | 部立 | 歌数 | 歌番号範囲 |")
    lines.append("| :--- | :--- | ---: | :--- |")
    for vol, cat, cnt, s_num, e_num in result.volume_summary:
        lines.append(f"| {_escape_md(vol)} | {_escape_md(cat)} | {cnt:,} | `#{s_num}`〜`#{e_num}` |")
    lines.append("")

    # 5. Top 10 longest Bluesky posts
    lines.append("## 5. 最長Blueskyポスト上位10首（300文字制限チェック）")
    lines.append("")
    lines.append(
        "標準フォーマット: `{kotobagaki}\\n{waka_display}\\n— {author}（玉葉和歌集・{category}・{number}）`（詞書・作者空欄時は省略）"
    )
    lines.append("")
    lines.append("| 順位 | 歌番号 | 部立 | 作者 | 総文字数 | 詞書 | 和歌 | 300文字以内 |")
    lines.append("| ---: | ---: | :--- | :--- | ---: | ---: | ---: | :---: |")
    for rank, entry in enumerate(result.longest_posts, 1):
        auth_disp = _escape_md(entry.author) if entry.author else "（空欄）"
        ok = "OK" if entry.post_len <= BLUESKY_MAX_CHARS else "NG"
        lines.append(
            f"| {rank} | #{entry.number} | {_escape_md(entry.category)} | {auth_disp} | "
            f"**{entry.post_len}** | {entry.kotobagaki_len} | {entry.waka_len} | {ok} |"
        )
    lines.append("")

    lines.append("### 最長左注リプライ上位5件（`【左注】{notes_text}`）")
    lines.append("")
    lines.append("| 順位 | 歌番号 | リプライ文字数 | 300文字以内 | 抜粋（先頭50文字） |")
    lines.append("| ---: | ---: | ---: | :---: | :--- |")
    for rank, (nlen, num, text) in enumerate(result.longest_notes, 1):
        ok = "OK" if nlen <= BLUESKY_MAX_CHARS else "NG"
        preview = text[:50] + ("…" if len(text) > 50 else "")
        lines.append(f"| {rank} | #{num} | **{nlen}** | {ok} | {_escape_md(preview)} |")
    lines.append("")

    return "\n".join(lines)


def write_build_report(report_text: str, report_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Atomically write the Markdown build report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_suffix(report_path.suffix + ".tmp")
    try:
        tmp_path.write_text(report_text, encoding="utf-8")
        tmp_path.replace(report_path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise CleansingError(
            f"ビルドレポートの書き込みに失敗しました ({report_path}): {exc}"
        ) from exc
    return report_path


def run_build_pipeline(
    nijl_path: Path = DEFAULT_NIJL_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
    volume_boundaries_path: Path = DEFAULT_VOLUME_BOUNDARIES_PATH,
    threads_path: Path = DEFAULT_THREADS_PATH,
    output_path: Path = DEFAULT_CLEAN_OUTPUT_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> tuple[BuildResult, Path, int, str, Path | None]:
    """Execute the end-to-end deterministic dataset build and verification pipeline."""
    raw_records = load_raw_nijl_records(nijl_path)
    overrides = load_cleansing_overrides(overrides_path)
    volume_boundaries = load_volume_boundaries(volume_boundaries_path)
    threads = load_threads_config(threads_path)

    result = build_clean_records(
        raw_records=raw_records,
        overrides=overrides,
        volume_boundaries=volume_boundaries,
        threads=threads,
        strict_full_dataset=True,
    )

    written_out, size_bytes, sha256_hex = write_clean_dataset(
        result.records, output_path
    )

    written_report: Path | None = None
    if report_path is not None:
        report_md = render_build_report(
            result,
            nijl_path=nijl_path,
            overrides_path=overrides_path,
            volume_boundaries_path=volume_boundaries_path,
            threads_path=threads_path,
            output_path=written_out,
            output_size_bytes=size_bytes,
            output_sha256=sha256_hex,
        )
        written_report = write_build_report(report_md, report_path)

    return result, written_out, size_bytes, sha256_hex, written_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "玉葉和歌集のクレンジング済みマスターデータ `data/gyokuyoshu_clean.json` を"
            "決定論的に生成・全件検証し、検証レポートを出力します。"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_NIJL_PATH,
        help=f"NIJL元データJSON（読み取り専用, default: {DEFAULT_NIJL_PATH}）",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES_PATH,
        help=f"オーバーライド辞書JSON（default: {DEFAULT_OVERRIDES_PATH}）",
    )
    parser.add_argument(
        "--volume-boundaries",
        type=Path,
        default=DEFAULT_VOLUME_BOUNDARIES_PATH,
        help=f"巻・部立境界補正定義JSON（default: {DEFAULT_VOLUME_BOUNDARIES_PATH}）",
    )
    parser.add_argument(
        "--threads",
        type=Path,
        default=DEFAULT_THREADS_PATH,
        help=f"贈答歌スレッド定義JSON（default: {DEFAULT_THREADS_PATH}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLEAN_OUTPUT_PATH,
        help=f"出力先クリーンJSONパス（default: {DEFAULT_CLEAN_OUTPUT_PATH}）",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"ビルド検証レポート出力パス（default: {DEFAULT_REPORT_PATH}）",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Markdownビルドレポートの書き出しをスキップする",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report_target = None if args.no_report else args.report

    try:
        result, out_path, size_bytes, sha256_hex, rep_path = run_build_pipeline(
            nijl_path=args.input,
            overrides_path=args.overrides,
            volume_boundaries_path=args.volume_boundaries,
            threads_path=args.threads,
            output_path=args.output,
            report_path=report_target,
        )
    except CleansingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Clean dataset written: {out_path} ({size_bytes:,} bytes, sha256={sha256_hex[:16]}...)")
    if rep_path is not None:
        rep_size = rep_path.stat().st_size
        print(f"Build report written:  {rep_path} ({rep_size:,} bytes)")
    print(f"Validated {len(result.records):,} poems ({len(result.validations)} assertions PASSED)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
