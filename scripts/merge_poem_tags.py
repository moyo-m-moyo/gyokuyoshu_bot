#!/usr/bin/env python3
"""Merge per-chunk tag JSON files into `data/poem_tags.json` in ascending poem order.

Reads `chunk_01_tags.json`..`chunk_28_tags.json` from `data/tagging_chunks/`,
checks chunk completeness and duplicate numbers, sorts all records in ascending
`number` order, validates the merged dataset with `tag_linter.lint_tag_records`,
and writes `data/poem_tags.json` using only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tag_linter import LintReport, lint_tag_records  # noqa: E402
from tag_schema import (  # noqa: E402
    DEFAULT_CHUNKS_DIR,
    DEFAULT_CLEAN_DATASET_PATH,
    DEFAULT_TAG_SCHEMA_PATH,
    ROOT_DIR,
    TaggingDataError,
    is_strict_int,
    load_clean_corpus,
    load_json_file,
    load_tag_schema,
)

DEFAULT_OUTPUT_PATH: Final[Path] = ROOT_DIR / "data" / "poem_tags.json"
_CHUNK_TAG_FILE_RE = re.compile(r"^chunk_(\d+)_tags\.json$")


@dataclass(frozen=True)
class MergeResult:
    """Summary of a completed chunk merge operation."""

    output_path: Path
    chunk_files: tuple[Path, ...]
    total_records: int
    lint_report: LintReport | None


def discover_chunk_tag_files(chunks_dir: Path) -> tuple[Path, ...]:
    """Return all `chunk_XX_tags.json` files sorted by numeric chunk index."""
    if not chunks_dir.exists() or not chunks_dir.is_dir():
        raise TaggingDataError(f"チャンクディレクトリが見つかりません: {chunks_dir}")

    matched: list[tuple[int, Path]] = []
    for entry in chunks_dir.iterdir():
        if not entry.is_file():
            continue
        m = _CHUNK_TAG_FILE_RE.match(entry.name)
        if m:
            matched.append((int(m.group(1)), entry))

    if not matched:
        raise TaggingDataError(f"タグチャンクファイル (`chunk_XX_tags.json`) が見つかりません: {chunks_dir}")

    matched.sort(key=lambda item: (item[0], item[1].name))
    return tuple(path for _, path in matched)


def load_and_merge_chunk_records(
    chunk_files: Sequence[Path],
    *,
    expected_chunk_count: int | None = None,
) -> list[dict[str, Any]]:
    """Load tag records from chunk files, verify uniqueness, and sort by `number`."""
    if not chunk_files:
        raise TaggingDataError("統合対象のチャンクファイルが1件も指定されていません。")

    if expected_chunk_count is not None and len(chunk_files) != expected_chunk_count:
        raise TaggingDataError(
            f"タグチャンクファイル数が期待値と一致しません: "
            f"expected={expected_chunk_count}, actual={len(chunk_files)}"
        )

    merged: list[dict[str, Any]] = []
    seen_numbers: dict[int, Path] = {}

    for path in chunk_files:
        raw = load_json_file(path)
        if not isinstance(raw, list):
            raise TaggingDataError(f"チャンクタグJSONのルートは配列である必要があります: {path}")

        for idx, rec in enumerate(raw):
            if not isinstance(rec, dict):
                raise TaggingDataError(
                    f"レコード[{idx}]は JSON オブジェクトである必要があります: {path}"
                )
            num = rec.get("number")
            if not is_strict_int(num):
                raise TaggingDataError(
                    f"レコード[{idx}]に整数 `number` がありません ({num!r}): {path}"
                )
            if num in seen_numbers:
                raise TaggingDataError(
                    f"歌番号 #{num} が複数チャンクに重複しています: "
                    f"{seen_numbers[num].name} と {path.name}"
                )
            seen_numbers[num] = path
            merged.append(rec)

    merged.sort(key=lambda rec: int(rec["number"]))
    return merged


def merge_poem_tags(
    *,
    chunks_dir: Path = DEFAULT_CHUNKS_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    dataset_path: Path = DEFAULT_CLEAN_DATASET_PATH,
    schema_path: Path = DEFAULT_TAG_SCHEMA_PATH,
    strict_chunk_count: bool = True,
    validate: bool = True,
    strict_warnings: bool = True,
) -> MergeResult:
    """Merge chunk tag files, validate via strict full linter, and write `output_path`."""
    schema = load_tag_schema(schema_path)
    chunk_files = discover_chunk_tag_files(chunks_dir)
    expected_chunks = schema.expected_chunk_count if strict_chunk_count else None
    merged_records = load_and_merge_chunk_records(
        chunk_files,
        expected_chunk_count=expected_chunks,
    )

    report: LintReport | None = None
    if validate:
        corpus = load_clean_corpus(dataset_path)
        report = lint_tag_records(
            merged_records,
            corpus,
            schema,
            partial=False,
        )
        if not report.passed:
            raise TaggingDataError(
                f"統合データのフルLinter検証に失敗しました:\n{report.format_text(max_issues=20)}"
            )
        if strict_warnings and len(report.warnings) > 0:
            raise TaggingDataError(
                f"統合データのフルLinter検証で Warning が検出されました:\n"
                f"{report.format_text(max_issues=20)}"
            )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(merged_records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise TaggingDataError(f"統合タグファイルの書き出しに失敗しました: {output_path} ({exc})") from exc

    return MergeResult(
        output_path=output_path,
        chunk_files=chunk_files,
        total_records=len(merged_records),
        lint_report=report,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="玉葉和歌集Bot Phase 2 チャンク別タグJSONを歌番号昇順で統合して data/poem_tags.json を生成",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=DEFAULT_CHUNKS_DIR,
        help=f"入力タグチャンクディレクトリ（デフォルト: {DEFAULT_CHUNKS_DIR}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"出力先タグJSONパス（デフォルト: {DEFAULT_OUTPUT_PATH}）",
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
        "--allow-warnings",
        action="store_true",
        help="フルLinterでWarningがあっても書き出しを許可する（デフォルトはWarningもエラー扱い）",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="統合時のフルLinter検証をスキップする",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = merge_poem_tags(
            chunks_dir=args.chunks_dir,
            output_path=args.output,
            dataset_path=args.dataset,
            schema_path=args.schema,
            strict_chunk_count=True,
            validate=not args.skip_validate,
            strict_warnings=not args.allow_warnings,
        )
    except TaggingDataError as exc:
        print(f"実行エラー: {exc}", file=sys.stderr)
        return 1

    print(
        f"Merged {len(result.chunk_files)} chunk files -> {result.output_path} "
        f"(total_records={result.total_records})"
    )
    if result.lint_report is not None:
        print(result.lint_report.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
