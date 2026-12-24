#!/usr/bin/env python3
"""CLI entrypoint for auditing Gyokuyoshu reply/response threads across 2,800 poems.

Reads `data/gyokuyoshu.json`, `data/cleansing_overrides.json`, and the cached
Nichibunken HTML via `scripts/nichibunken_parser.py` in read-only mode,
classifies all reply/response candidates into Categories 1-3, computes lottery
pool and notes-ordering impacts, and writes a complete unabridged Markdown
report to `~/agy_gyokuyoshu_thread_audit.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nichibunken_parser import DEFAULT_CACHE_PATH  # noqa: E402
from thread_audit_models import (  # noqa: E402
    DEFAULT_NIJL_PATH,
    DEFAULT_OVERRIDES_PATH,
    DEFAULT_REPORT_PATH,
    ThreadAuditError,
    ThreadAuditResult,
)
from thread_classifier import audit_threads  # noqa: E402
from thread_corpus import load_honka_corpus  # noqa: E402
from thread_report import render_audit_report, write_audit_report  # noqa: E402


def run_thread_audit(
    nijl_path: Path = DEFAULT_NIJL_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
    nb_cache_path: Path = DEFAULT_CACHE_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> tuple[ThreadAuditResult, Path]:
    """Execute the complete audit pipeline and write the Markdown report."""
    poems = load_honka_corpus(
        nijl_path=nijl_path,
        overrides_path=overrides_path,
        nb_cache_path=nb_cache_path,
    )
    result = audit_threads(
        poems=poems,
        nijl_path=nijl_path,
        overrides_path=overrides_path,
        nb_cache_path=nb_cache_path,
    )
    report_text = render_audit_report(result)
    written_path = write_audit_report(report_text, output_path)
    return result, written_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "玉葉和歌集本編2,800首から贈答歌・返歌スレッド候補を抽出し、"
            "区分1〜3へ分類してMarkdown監査レポートを出力します。"
        )
    )
    parser.add_argument(
        "--nijl",
        type=Path,
        default=DEFAULT_NIJL_PATH,
        help=f"NIJL JSON path (read-only, default: {DEFAULT_NIJL_PATH})",
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES_PATH,
        help=f"Cleansing overrides JSON path (default: {DEFAULT_OVERRIDES_PATH})",
    )
    parser.add_argument(
        "--nb-cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"Cached Nichibunken HTML path (default: {DEFAULT_CACHE_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Output Markdown report path (default: {DEFAULT_REPORT_PATH})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result, written_path = run_thread_audit(
            nijl_path=args.nijl,
            overrides_path=args.overrides,
            nb_cache_path=args.nb_cache,
            output_path=args.output,
        )
    except ThreadAuditError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    s = result.stats
    size_bytes = written_path.stat().st_size
    print(f"Report written: {written_path} ({size_bytes:,} bytes)")
    print(
        f"Honka: {s.total_honka} | Volume corrected: {s.volume_corrected_count} | "
        f"Cat1 threads: {s.cat1_thread_count} ({s.cat1_poem_count} poems: "
        f"2-chain={s.chain_len_2_count}, 3-chain={s.chain_len_3_count}, "
        f"4+-chain={s.chain_len_4plus_count})"
    )
    print(
        f"Cat2 standalone: {s.cat2_count} | Cat3 gray: {s.cat3_count} | "
        f"Cat1 notes conflicts: {s.cat1_notes_conflict_count} | "
        f"Lottery pool: {s.lottery_pool_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
