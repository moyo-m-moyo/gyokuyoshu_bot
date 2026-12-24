#!/usr/bin/env python3
"""Prepare 100-unit tagging chunks from `data/gyokuyoshu_clean.json`.

Extracts all 2,732 selectable units (`is_selectable == true`), embeds `reply_poem`
for all 68 exchange-thread parent poems, and writes `chunk_01.json`..`chunk_28.json`
under `data/tagging_chunks/` (which is `.gitignore`d).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tag_schema import (  # noqa: E402
    DEFAULT_CHUNKS_DIR,
    DEFAULT_CLEAN_DATASET_PATH,
    DEFAULT_TAG_SCHEMA_PATH,
    CleanCorpus,
    TaggingDataError,
    TagSchemaConfig,
    load_clean_corpus,
    load_tag_schema,
)


@dataclass(frozen=True)
class ChunkSummary:
    """Metadata summary for a single generated tagging chunk file."""

    chunk_index: int
    filename: str
    path: Path
    unit_count: int
    start_number: int
    end_number: int
    thread_count: int
    category_counts: dict[str, int]


@dataclass(frozen=True)
class ChunkGenerationResult:
    """Complete result of generating tagging chunks on disk."""

    output_dir: Path
    chunk_size: int
    total_units: int
    total_threads: int
    chunks: tuple[ChunkSummary, ...]


def build_tagging_units(
    corpus: CleanCorpus,
    schema: TagSchemaConfig,
    *,
    strict_full_dataset: bool = True,
) -> list[dict[str, Any]]:
    """Build ordered tagging unit dicts for all selectable poems in the corpus."""
    if strict_full_dataset:
        if len(corpus.poems_by_number) != schema.expected_total_poems:
            raise TaggingDataError(
                f"総歌数が期待値と一致しません: expected={schema.expected_total_poems}, "
                f"actual={len(corpus.poems_by_number)}"
            )
        if len(corpus.selectable_numbers) != schema.expected_selectable_units:
            raise TaggingDataError(
                f"抽選対象ユニット数が期待値と一致しません: expected={schema.expected_selectable_units}, "
                f"actual={len(corpus.selectable_numbers)}"
            )
        if len(corpus.non_selectable_set) != schema.expected_reply_poems:
            raise TaggingDataError(
                f"非抽選（子歌）数が期待値と一致しません: expected={schema.expected_reply_poems}, "
                f"actual={len(corpus.non_selectable_set)}"
            )

    units: list[dict[str, Any]] = []
    attached_children: set[int] = set()

    for number in corpus.selectable_numbers:
        poem = corpus.poems_by_number[number]
        unit: dict[str, Any] = {
            "number": poem.number,
            "category": poem.category,
            "author": poem.author,
            "kotobagaki": poem.kotobagaki,
            "waka_display": poem.waka_display,
            "notes_text": poem.notes_text,
        }

        if poem.reply_children:
            if len(poem.reply_children) != 1:
                raise TaggingDataError(
                    f"贈答親歌 #{poem.number} の子歌数が1ではありません: {poem.reply_children!r}"
                )
            child_num = poem.reply_children[0]
            child = corpus.poems_by_number.get(child_num)
            if child is None:
                raise TaggingDataError(
                    f"贈答親歌 #{poem.number} の子歌 #{child_num} がコーパスに存在しません。"
                )
            if child.is_selectable:
                raise TaggingDataError(
                    f"贈答子歌 #{child_num} の `is_selectable` が True になっています。"
                )
            if child.reply_to != poem.number:
                raise TaggingDataError(
                    f"贈答子歌 #{child_num} の `reply_to` ({child.reply_to}) が親歌 #{poem.number} と不一致です。"
                )
            if child_num in attached_children:
                raise TaggingDataError(
                    f"贈答子歌 #{child_num} が複数の親歌に紐づいています。"
                )
            attached_children.add(child_num)

            reply_obj: dict[str, Any] = {
                "number": child.number,
                "author": child.author,
                "kotobagaki": child.kotobagaki,
                "waka_display": child.waka_display,
            }
            if child.notes_text is not None:
                reply_obj["notes_text"] = child.notes_text
            unit["reply_poem"] = reply_obj
        elif poem.thread_role == "root":
            raise TaggingDataError(
                f"歌番号 #{poem.number} は `thread_role=='root'` ですが `reply_children` が空です。"
            )

        units.append(unit)

    if strict_full_dataset and attached_children != corpus.non_selectable_set:
        unattached = sorted(corpus.non_selectable_set - attached_children)
        raise TaggingDataError(
            f"親歌に紐づいていない非抽選子歌が存在します: {unattached}"
        )

    return units


def split_into_chunks(
    units: Sequence[dict[str, Any]],
    chunk_size: int = 100,
) -> list[list[dict[str, Any]]]:
    """Split an ordered sequence of tagging units into fixed-size chunks."""
    if chunk_size <= 0:
        raise TaggingDataError(f"`chunk_size` は正の整数である必要があります: actual={chunk_size}")
    return [list(units[i : i + chunk_size]) for i in range(0, len(units), chunk_size)]


def write_tagging_chunks(
    *,
    dataset_path: Path = DEFAULT_CLEAN_DATASET_PATH,
    schema_path: Path = DEFAULT_TAG_SCHEMA_PATH,
    output_dir: Path = DEFAULT_CHUNKS_DIR,
    chunk_size: int | None = None,
    strict_full_dataset: bool = True,
) -> ChunkGenerationResult:
    """Generate and write chunk JSON files to `output_dir`, returning full summaries."""
    schema = load_tag_schema(schema_path)
    corpus = load_clean_corpus(dataset_path)
    effective_chunk_size = schema.default_chunk_size if chunk_size is None else chunk_size

    units = build_tagging_units(corpus, schema, strict_full_dataset=strict_full_dataset)
    chunk_lists = split_into_chunks(units, chunk_size=effective_chunk_size)

    if strict_full_dataset and effective_chunk_size == schema.default_chunk_size:
        if len(chunk_lists) != schema.expected_chunk_count:
            raise TaggingDataError(
                f"チャンク数が期待値と一致しません: expected={schema.expected_chunk_count}, "
                f"actual={len(chunk_lists)}"
            )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        for stale_file in output_dir.glob("chunk_*.json"):
            stale_file.unlink()
    except OSError as exc:
        raise TaggingDataError(f"出力ディレクトリの準備に失敗しました: {output_dir} ({exc})") from exc

    pad_width = max(2, len(str(len(chunk_lists))))
    summaries: list[ChunkSummary] = []
    total_threads = 0

    for idx, chunk_units in enumerate(chunk_lists, start=1):
        filename = f"chunk_{idx:0{pad_width}d}.json"
        chunk_path = output_dir / filename
        try:
            chunk_path.write_text(
                json.dumps(chunk_units, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise TaggingDataError(f"チャンクファイルの書き出しに失敗しました: {chunk_path} ({exc})") from exc

        thread_count = sum(1 for u in chunk_units if "reply_poem" in u)
        total_threads += thread_count
        cat_counts: dict[str, int] = dict(Counter(str(u["category"]) for u in chunk_units))
        summaries.append(
            ChunkSummary(
                chunk_index=idx,
                filename=filename,
                path=chunk_path,
                unit_count=len(chunk_units),
                start_number=int(chunk_units[0]["number"]),
                end_number=int(chunk_units[-1]["number"]),
                thread_count=thread_count,
                category_counts=cat_counts,
            )
        )

    return ChunkGenerationResult(
        output_dir=output_dir,
        chunk_size=effective_chunk_size,
        total_units=len(units),
        total_threads=total_threads,
        chunks=tuple(summaries),
    )


def format_generation_summary(result: ChunkGenerationResult) -> str:
    """Format a concise CLI summary table of generated tagging chunks."""
    lines = [
        f"Generated {len(result.chunks)} chunks in {result.output_dir} "
        f"(total_units={result.total_units}, threads={result.total_threads}, chunk_size={result.chunk_size})"
    ]
    for ch in result.chunks:
        cats = ", ".join(f"{cat}:{cnt}" for cat, cnt in ch.category_counts.items())
        lines.append(
            f"  {ch.filename}: {ch.unit_count:3d} units "
            f"(#{ch.start_number:04d}-#{ch.end_number:04d}, threads={ch.thread_count:2d}) | {cats}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="玉葉和歌集Bot Phase 2 タグ付け用チャンク分割スクリプト",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_CLEAN_DATASET_PATH,
        help=f"入力クリーンデータセットパス（デフォルト: {DEFAULT_CLEAN_DATASET_PATH}）",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_TAG_SCHEMA_PATH,
        help=f"タグスキーマ定義パス（デフォルト: {DEFAULT_TAG_SCHEMA_PATH}）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CHUNKS_DIR,
        help=f"チャンク出力ディレクトリ（デフォルト: {DEFAULT_CHUNKS_DIR}）",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="1チャンクあたりのユニット数（デフォルト: スキーマ定義の 100）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = write_tagging_chunks(
            dataset_path=args.dataset,
            schema_path=args.schema,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            strict_full_dataset=True,
        )
    except TaggingDataError as exc:
        print(f"実行エラー: {exc}", file=sys.stderr)
        return 2

    print(format_generation_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
