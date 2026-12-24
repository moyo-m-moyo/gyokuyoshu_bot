#!/usr/bin/env python3
"""Strict linter CLI and library for Phase 2 poem tagging data.

Validates `data/poem_tags.json` (full mode: 2,732 selectable units) or single
chunk tag files (`--partial` mode) against `data/gyokuyoshu_clean.json` and
`data/tag_schema.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tag_schema import (  # noqa: E402
    DEFAULT_CLEAN_DATASET_PATH,
    DEFAULT_TAG_SCHEMA_PATH,
    CleanCorpus,
    TaggingDataError,
    TagSchemaConfig,
    is_strict_int,
    load_clean_corpus,
    load_json_file,
    load_tag_schema,
)

Severity = Literal["ERROR", "WARNING"]
LintMode = Literal["full", "partial"]

_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_MULTI_EVIDENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[/／;；\n]")


@dataclass(frozen=True)
class LintIssue:
    """Single validation error or warning produced by the tag linter."""

    severity: Severity
    code: str
    number: int | None
    message: str
    record_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "number": self.number,
            "record_index": self.record_index,
            "message": self.message,
        }


@dataclass(frozen=True)
class LintReport:
    """Aggregated result of linting a tag dataset or chunk."""

    mode: LintMode
    total_records: int
    expected_selectable_count: int
    errors: tuple[LintIssue, ...]
    warnings: tuple[LintIssue, ...]

    @property
    def passed(self) -> bool:
        """True iff zero ERROR-level issues were found."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "passed": self.passed,
            "total_records": self.total_records,
            "expected_selectable_count": self.expected_selectable_count,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }

    def format_text(self, *, max_issues: int | None = None) -> str:
        """Format a human-readable validation report."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"[{status}] mode={self.mode} records={self.total_records} "
            f"(expected_selectable={self.expected_selectable_count}) "
            f"errors={len(self.errors)} warnings={len(self.warnings)}"
        ]

        def _append_section(title: str, issues: tuple[LintIssue, ...]) -> None:
            if not issues:
                return
            lines.append(f"\n--- {title} ({len(issues)}) ---")
            shown = issues if max_issues is None else issues[:max_issues]
            for issue in shown:
                loc = f"#{issue.number}" if issue.number is not None else f"idx={issue.record_index}"
                lines.append(f"  [{issue.severity}] {issue.code} ({loc}): {issue.message}")
            if max_issues is not None and len(issues) > max_issues:
                lines.append(f"  ... 他 {len(issues) - max_issues} 件省略")

        _append_section("ERRORS", self.errors)
        _append_section("WARNINGS", self.warnings)
        return "\n".join(lines)


def _phrase_exists_in_texts(phrase: str, texts: Sequence[str]) -> bool:
    """Check if a single non-empty phrase exists in any source text field.

    Checks both exact substring match and whitespace-collapsed match (so waka
    clause spacing in `waka_display` does not cause false failures).
    """
    stripped = phrase.strip()
    if not stripped:
        return False
    compact_phrase = _WHITESPACE_RE.sub("", stripped)
    if not compact_phrase:
        return False

    for text in texts:
        if stripped in text:
            return True
        if compact_phrase in _WHITESPACE_RE.sub("", text):
            return True
    return False


def evidence_exists_in_texts(evidence: str, texts: Sequence[str]) -> bool:
    """Verify `event_evidence` exists verbatim in the poem unit's texts.

    Supports either a single verbatim phrase or multiple phrases explicitly
    delimited by `/`, `／`, `;`, `；`, or newline (for multi-event poems),
    requiring EVERY segment to exist in the unit's texts.
    """
    stripped = evidence.strip()
    if not stripped:
        return False
    if _phrase_exists_in_texts(stripped, texts):
        return True

    if _MULTI_EVIDENCE_SPLIT_RE.search(stripped):
        parts = _MULTI_EVIDENCE_SPLIT_RE.split(stripped)
        if not parts:
            return False
        cleaned_parts = [part.strip() for part in parts]
        if any(not part for part in cleaned_parts):
            return False
        return all(_phrase_exists_in_texts(part, texts) for part in cleaned_parts)

    return False


def find_strong_time_keywords(
    texts: Sequence[str],
    schema: TagSchemaConfig,
) -> tuple[tuple[str, str], ...]:
    """Return all `(time_slot, keyword)` hits found in the given texts."""
    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for slot, keywords in schema.strong_time_keywords.items():
        for kw in keywords:
            if any(kw in text for text in texts):
                pair = (slot, kw)
                if pair not in seen:
                    seen.add(pair)
                    hits.append(pair)
    return tuple(hits)


def _validate_enum_list(
    value: Any,
    *,
    field_name: str,
    allowed_values: frozenset[str],
    any_value: str | None,
    allow_empty: bool,
    number: int | None,
    record_index: int,
    errors: list[LintIssue],
    type_code: str,
    empty_code: str | None,
    invalid_value_code: str,
    duplicate_code: str,
    any_mixed_code: str | None,
) -> list[str] | None:
    """Validate a string-enum list field and return validated list or None on error."""
    if not isinstance(value, list):
        errors.append(
            LintIssue(
                severity="ERROR",
                code=type_code,
                number=number,
                record_index=record_index,
                message=f"`{field_name}` は配列 (list[str]) である必要があります: actual={type(value).__name__}",
            )
        )
        return None

    if not allow_empty and len(value) == 0:
        assert empty_code is not None
        errors.append(
            LintIssue(
                severity="ERROR",
                code=empty_code,
                number=number,
                record_index=record_index,
                message=f"`{field_name}` に空配列は指定できません。",
            )
        )
        return None

    valid_items: list[str] = []
    seen: set[str] = set()
    has_invalid = False
    for elem in value:
        if not isinstance(elem, str) or elem not in allowed_values:
            has_invalid = True
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code=invalid_value_code,
                    number=number,
                    record_index=record_index,
                    message=f"`{field_name}` に未定義または型不正な値が含まれています: {elem!r}",
                )
            )
            continue
        if elem in seen:
            has_invalid = True
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code=duplicate_code,
                    number=number,
                    record_index=record_index,
                    message=f"`{field_name}` 内で値 `{elem}` が重複しています。",
                )
            )
            continue
        seen.add(elem)
        valid_items.append(elem)

    if any_value is not None and any_value in seen and len(value) > 1:
        assert any_mixed_code is not None
        has_invalid = True
        errors.append(
            LintIssue(
                severity="ERROR",
                code=any_mixed_code,
                number=number,
                record_index=record_index,
                message=f"`{field_name}` で `{any_value}` と具体値を混在させることはできません: {value!r}",
            )
        )

    return None if has_invalid else valid_items


def _format_number_preview(numbers: Sequence[int], limit: int = 20) -> str:
    if len(numbers) <= limit:
        return ", ".join(str(n) for n in numbers)
    head = ", ".join(str(n) for n in numbers[:limit])
    return f"{head}, ... (他 {len(numbers) - limit} 件)"


def lint_tag_records(
    records: Any,
    corpus: CleanCorpus,
    schema: TagSchemaConfig,
    *,
    partial: bool = False,
    expected_numbers: Collection[int] | None = None,
) -> LintReport:
    """Validate tag records in memory against the clean corpus and schema."""
    mode: LintMode = "partial" if partial else "full"
    expected_count = (
        len(set(expected_numbers))
        if (partial and expected_numbers is not None)
        else len(corpus.selectable_set)
    )

    if not isinstance(records, list):
        return LintReport(
            mode=mode,
            total_records=0,
            expected_selectable_count=expected_count,
            errors=(
                LintIssue(
                    severity="ERROR",
                    code="INVALID_ROOT_TYPE",
                    number=None,
                    record_index=None,
                    message=f"タグJSONのルートは配列である必要があります: actual={type(records).__name__}",
                ),
            ),
            warnings=(),
        )

    errors: list[LintIssue] = []
    warnings: list[LintIssue] = []
    seen_numbers: set[int] = set()
    seen_selectable_numbers: set[int] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="INVALID_RECORD_TYPE",
                    number=None,
                    record_index=idx,
                    message=f"レコード[{idx}]は JSON オブジェクトである必要があります: actual={type(rec).__name__}",
                )
            )
            continue

        raw_number = rec.get("number")
        number: int | None = raw_number if is_strict_int(raw_number) else None

        # Unknown / missing fields
        rec_keys = set(rec.keys())
        unknown_keys = sorted(rec_keys - schema.allowed_fields)
        if unknown_keys:
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="UNKNOWN_FIELDS",
                    number=number,
                    record_index=idx,
                    message=f"スキーマ未定義のフィールドが含まれています: {unknown_keys}",
                )
            )

        missing_keys = sorted(schema.required_fields - rec_keys)
        if missing_keys:
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="MISSING_REQUIRED_FIELDS",
                    number=number,
                    record_index=idx,
                    message=f"必須フィールドが欠落しています: {missing_keys}",
                )
            )

        # 1. Validate `number` and corpus membership
        poem = None
        if number is None:
            if "number" in rec:
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="INVALID_NUMBER_TYPE",
                        number=None,
                        record_index=idx,
                        message=f"`number` は整数である必要があります: actual={raw_number!r}",
                    )
                )
        else:
            if number in seen_numbers:
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="DUPLICATE_NUMBER",
                        number=number,
                        record_index=idx,
                        message=f"歌番号 #{number} が重複しています。",
                    )
                )
            else:
                seen_numbers.add(number)

            poem = corpus.poems_by_number.get(number)
            if poem is None:
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="OUT_OF_RANGE_NUMBER",
                        number=number,
                        record_index=idx,
                        message=f"歌番号 #{number} はコーパスに存在しません（範囲外）。",
                    )
                )
            elif not poem.is_selectable:
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="NON_SELECTABLE_CHILD_INCLUDED",
                        number=number,
                        record_index=idx,
                        message=(
                            f"歌番号 #{number} は抽選対象外（is_selectable=false, "
                            f"thread_id={poem.thread_id}, reply_to=#{poem.reply_to}）の子歌です。"
                        ),
                    )
                )
            else:
                seen_selectable_numbers.add(number)

        # 2. Validate `seasons`, `time_slots`, `events`
        valid_seasons: list[str] | None = None
        if "seasons" in rec:
            valid_seasons = _validate_enum_list(
                rec["seasons"],
                field_name="seasons",
                allowed_values=schema.allowed_seasons,
                any_value=schema.any_season,
                allow_empty=False,
                number=number,
                record_index=idx,
                errors=errors,
                type_code="INVALID_SEASONS_TYPE",
                empty_code="EMPTY_SEASONS",
                invalid_value_code="INVALID_SEASON_VALUE",
                duplicate_code="DUPLICATE_SEASON_VALUE",
                any_mixed_code="SEASONS_ANY_MIXED",
            )

        valid_time_slots: list[str] | None = None
        if "time_slots" in rec:
            valid_time_slots = _validate_enum_list(
                rec["time_slots"],
                field_name="time_slots",
                allowed_values=schema.allowed_time_slots,
                any_value=schema.any_time_slot,
                allow_empty=False,
                number=number,
                record_index=idx,
                errors=errors,
                type_code="INVALID_TIME_SLOTS_TYPE",
                empty_code="EMPTY_TIME_SLOTS",
                invalid_value_code="INVALID_TIME_SLOT_VALUE",
                duplicate_code="DUPLICATE_TIME_SLOT_VALUE",
                any_mixed_code="TIME_SLOTS_ANY_MIXED",
            )

        valid_events: list[str] | None = None
        if "events" in rec:
            valid_events = _validate_enum_list(
                rec["events"],
                field_name="events",
                allowed_values=schema.allowed_events,
                any_value=None,
                allow_empty=True,
                number=number,
                record_index=idx,
                errors=errors,
                type_code="INVALID_EVENTS_TYPE",
                empty_code=None,
                invalid_value_code="INVALID_EVENT_VALUE",
                duplicate_code="DUPLICATE_EVENT_VALUE",
                any_mixed_code=None,
            )

        # 3. Seasonal category consistency
        if poem is not None and poem.is_selectable and valid_seasons is not None:
            required_season = schema.seasonal_category_requirements.get(poem.category)
            if required_season is not None and required_season not in valid_seasons:
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="SEASONAL_CATEGORY_MISMATCH",
                        number=number,
                        record_index=idx,
                        message=(
                            f"部立 `{poem.category}` の歌は `seasons` に `{required_season}` "
                            f"を必ず含む必要があります（`any` 不可）: actual={valid_seasons!r}"
                        ),
                    )
                )

        # 4 & 5. `events` <-> `event_evidence` consistency and verbatim presence
        if "event_evidence" in rec:
            evidence = rec["event_evidence"]
            if evidence is not None and not isinstance(evidence, str):
                errors.append(
                    LintIssue(
                        severity="ERROR",
                        code="INVALID_EVENT_EVIDENCE_TYPE",
                        number=number,
                        record_index=idx,
                        message=(
                            "`event_evidence` は文字列または null である必要があります: "
                            f"actual={type(evidence).__name__}"
                        ),
                    )
                )
            elif valid_events is not None:
                if len(valid_events) > 0:
                    if evidence is None or evidence.strip() == "":
                        errors.append(
                            LintIssue(
                                severity="ERROR",
                                code="MISSING_EVENT_EVIDENCE",
                                number=number,
                                record_index=idx,
                                message=(
                                    f"`events` ({valid_events}) が非空ですが "
                                    "`event_evidence` が空または null です。"
                                ),
                            )
                        )
                    elif poem is not None and poem.is_selectable:
                        unit_texts = corpus.get_unit_evidence_texts(poem.number)
                        if not evidence_exists_in_texts(evidence, unit_texts):
                            errors.append(
                                LintIssue(
                                    severity="ERROR",
                                    code="EVENT_EVIDENCE_NOT_FOUND",
                                    number=number,
                                    record_index=idx,
                                    message=(
                                        f"`event_evidence` ({evidence!r}) が当該歌（および贈答子歌・左注）の"
                                        "詞書・和歌本文・左注のいずれにも実在しません。"
                                    ),
                                )
                            )
                else:
                    if evidence is not None:
                        errors.append(
                            LintIssue(
                                severity="ERROR",
                                code="UNEXPECTED_EVENT_EVIDENCE",
                                number=number,
                                record_index=idx,
                                message=(
                                    "`events` が空配列の場合は `event_evidence` を null にする必要があります: "
                                    f"actual={evidence!r}"
                                ),
                            )
                        )

        # Validate optional `time_override_reason` type
        override_reason = rec.get("time_override_reason")
        if "time_override_reason" in rec and override_reason is not None and not isinstance(
            override_reason, str
        ):
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="INVALID_TIME_OVERRIDE_REASON_TYPE",
                    number=number,
                    record_index=idx,
                    message=(
                        "`time_override_reason` は文字列または null である必要があります: "
                        f"actual={type(override_reason).__name__}"
                    ),
                )
            )

        # Warnings (only when poem and time_slots are valid)
        if poem is not None and poem.is_selectable and valid_time_slots is not None:
            # Warning 1: Strong time keyword present with time_slots == ["any"] and no override reason
            if valid_time_slots == [schema.any_time_slot]:
                has_override = isinstance(override_reason, str) and override_reason.strip() != ""
                if not has_override:
                    time_texts = corpus.get_unit_time_texts(poem.number)
                    hits = find_strong_time_keywords(time_texts, schema)
                    if hits:
                        hit_summary = ", ".join(f"{kw}({slot})" for slot, kw in hits)
                        warnings.append(
                            LintIssue(
                                severity="WARNING",
                                code="STRONG_TIME_KEYWORD_WITH_ANY",
                                number=number,
                                record_index=idx,
                                message=(
                                    f"強い時間帯語 [{hit_summary}] が本文/詞書にありますが "
                                    "`time_slots == [\"any\"]` かつ `time_override_reason` が未記入です。"
                                ),
                            )
                        )
            # Warning 2: 4 or more specific time_slots assigned
            elif len(valid_time_slots) >= schema.excessive_slot_warning_threshold:
                warnings.append(
                    LintIssue(
                        severity="WARNING",
                        code="EXCESSIVE_TIME_SLOTS",
                        number=number,
                        record_index=idx,
                        message=(
                            f"1首に {len(valid_time_slots)} 個の `time_slots` ({valid_time_slots}) が付与されています。"
                            "`[\"any\"]` の適用を検討してください。"
                        ),
                    )
                )

    # Full-mode coverage check (or chunk-expected coverage check)
    if not partial:
        missing_numbers = sorted(corpus.selectable_set - seen_selectable_numbers)
        if missing_numbers:
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="MISSING_SELECTABLE_POEMS",
                    number=None,
                    record_index=None,
                    message=(
                        f"抽選対象ユニットが {len(missing_numbers)} 件欠落しています "
                        f"(expected={len(corpus.selectable_set)}, covered={len(seen_selectable_numbers)}): "
                        f"[{_format_number_preview(missing_numbers)}]"
                    ),
                )
            )
    elif expected_numbers is not None:
        expected_set = set(expected_numbers)
        missing_expected = sorted(expected_set - seen_selectable_numbers)
        if missing_expected:
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="MISSING_EXPECTED_CHUNK_POEMS",
                    number=None,
                    record_index=None,
                    message=(
                        f"指定チャンクの歌が {len(missing_expected)} 件欠落しています: "
                        f"[{_format_number_preview(missing_expected)}]"
                    ),
                )
            )
        unexpected_numbers = sorted(seen_selectable_numbers - expected_set)
        if unexpected_numbers:
            errors.append(
                LintIssue(
                    severity="ERROR",
                    code="UNEXPECTED_CHUNK_POEMS",
                    number=None,
                    record_index=None,
                    message=(
                        f"指定チャンクに含まれない歌番号が {len(unexpected_numbers)} 件含まれています: "
                        f"[{_format_number_preview(unexpected_numbers)}]"
                    ),
                )
            )

    return LintReport(
        mode=mode,
        total_records=len(records),
        expected_selectable_count=expected_count,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def load_expected_numbers_from_chunk(chunk_path: Path) -> tuple[int, ...]:
    """Extract expected poem numbers from a prepared tagging chunk JSON file."""
    raw = load_json_file(chunk_path)
    if not isinstance(raw, list):
        raise TaggingDataError(f"チャンクJSONのルートは配列である必要があります: {chunk_path}")
    numbers: list[int] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict) or not is_strict_int(item.get("number")):
            raise TaggingDataError(
                f"チャンクJSONのレコード[{idx}]に整数 `number` がありません: {chunk_path}"
            )
        numbers.append(int(item["number"]))
    return tuple(numbers)


def lint_tag_file(
    tags_path: Path,
    *,
    dataset_path: Path = DEFAULT_CLEAN_DATASET_PATH,
    schema_path: Path = DEFAULT_TAG_SCHEMA_PATH,
    partial: bool = False,
    expected_chunk_path: Path | None = None,
) -> LintReport:
    """Load corpus, schema, and tag file from disk and run full or partial linting."""
    schema = load_tag_schema(schema_path)
    corpus = load_clean_corpus(dataset_path)
    records = load_json_file(tags_path)
    expected_numbers = (
        load_expected_numbers_from_chunk(expected_chunk_path)
        if expected_chunk_path is not None
        else None
    )
    return lint_tag_records(
        records,
        corpus,
        schema,
        partial=partial,
        expected_numbers=expected_numbers,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="玉葉和歌集Bot Phase 2 タグデータ厳格Linter",
    )
    parser.add_argument(
        "tags_path",
        type=Path,
        help="検証対象のタグJSONファイルパス（例: data/poem_tags.json または単一チャンク出力）",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_CLEAN_DATASET_PATH,
        help=f"照合用クリーンデータセットパス（デフォルト: {DEFAULT_CLEAN_DATASET_PATH}）",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_TAG_SCHEMA_PATH,
        help=f"タグスキーマ定義パス（デフォルト: {DEFAULT_TAG_SCHEMA_PATH}）",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="チャンク単位の部分検証モード（全2,732件の網羅チェックを無効化）",
    )
    parser.add_argument(
        "--expected-numbers-from",
        type=Path,
        default=None,
        help="--partial 時に照合する入力チャンクJSONパス（指定チャンク内歌番号の過不足を検証）",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Warning が1件以上ある場合も終了コード 1 を返す",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="検証結果をJSON形式で出力する",
    )
    parser.add_argument(
        "--max-issues",
        type=int,
        default=None,
        help="テキスト出力時に表示するエラー/警告の最大件数",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.expected_numbers_from is not None and not args.partial:
        print(
            "エラー: --expected-numbers-from は --partial と併用してください。",
            file=sys.stderr,
        )
        return 2

    try:
        report = lint_tag_file(
            args.tags_path,
            dataset_path=args.dataset,
            schema_path=args.schema,
            partial=args.partial,
            expected_chunk_path=args.expected_numbers_from,
        )
    except TaggingDataError as exc:
        print(f"実行エラー: {exc}", file=sys.stderr)
        return 2

    if args.output_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.format_text(max_issues=args.max_issues))

    if not report.passed:
        return 1
    if args.strict_warnings and len(report.warnings) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
