#!/usr/bin/env python3
"""Generate the Iwanami Bunko verification checklist Markdown for Gyokuyoshu.

Reads `data/gyokuyoshu.json` (read-only) and `data/reference/nichibunken_waka_i016.html`
via `scripts/iwanami_checklist_data.py` and writes a complete, unabridged verification
checklist (index table + 21 detailed blocks in ascending poem-number order) to
`~/agy_gyokuyoshu_iwanami_checklist.md`.

Uses only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from iwanami_checklist_data import (  # noqa: E402
    DEFAULT_NIJL_PATH,
    ChecklistDataset,
    ChecklistGenerationError,
    ChecklistItem,
    PoemFullRecord,
    build_checklist_dataset,
)
from nichibunken_parser import DEFAULT_CACHE_PATH  # noqa: E402

DEFAULT_OUTPUT_PATH: Final[Path] = (
    Path.home() / "agy_gyokuyoshu_iwanami_checklist.md"
)


def _escape_table_cell(text: str) -> str:
    """Escape pipes and newlines for clean Markdown table rendering."""
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _format_field_value(value: str, empty_placeholder: str) -> str:
    """Return exact field value or explicit empty placeholder without truncation."""
    return value if value != "" else empty_placeholder


def _render_index_table(items: Sequence[ChecklistItem]) -> list[str]:
    """Render the top-level 21-poem index table."""
    lines: list[str] = [
        f"## 一覧インデックス（全{len(items)}首・歌番号昇順）",
        "",
        "| チェック | 歌番号 | 補正後の巻・位置 | 確認区分 | 確認ポイント要約 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in items:
        pos = item.poem.corrected_position
        loc_text = f"{pos.display_name}（{pos.format_position_compact()}）"
        if pos.is_nijl_mismatch:
            loc_text += f" ※NIJL:{pos.nijl_category}"
        row = (
            f"| - [ ] | #{item.poem.number} | "
            f"{_escape_table_cell(loc_text)} | "
            f"{_escape_table_cell(item.category_label)} | "
            f"{_escape_table_cell(item.summary_point)} |"
        )
        lines.append(row)
    lines.append("")
    return lines


def _render_neighbor_block(
    heading: str,
    neighbor: PoemFullRecord | None,
    expected_number: int,
) -> list[str]:
    """Render one unabridged neighbor poem block (`#n-1` or `#n+1`)."""
    lines: list[str] = []
    if neighbor is None:
        lines.append(f"- **{heading} (`#{expected_number}`)**: （該当歌なし）")
        return lines

    pos = neighbor.corrected_position
    lines.append(f"- **{heading} (`#{neighbor.number}`)**:")
    lines.append(f"  - **補正後の巻・位置**: {pos.format_position_long()}")
    mismatch_note = pos.format_mismatch_note()
    if mismatch_note:
        lines.append(f"  - **巻境界注記**: {mismatch_note}")
    lines.append(
        f"  - **作者（NIJL原表記）**: {_format_field_value(neighbor.author, '（空欄）')}"
    )
    lines.append(
        f"  - **詞書（全文）**: {_format_field_value(neighbor.kotobagaki, '（なし）')}"
    )
    lines.append(f"  - **和歌本文（全文）**: {neighbor.waka_display}")
    if neighbor.notes:
        lines.append(f"  - **左注（全文）**: {neighbor.notes}")
    return lines


def _render_detail_block(item: ChecklistItem) -> list[str]:
    """Render a complete unabridged detail block for one checklist target poem."""
    poem = item.poem
    pos = poem.corrected_position
    header_line = (
        f"- [ ] #{poem.number} | "
        f"{pos.display_name}（{pos.format_position_compact()}） | "
        f"{item.category_label}"
    )

    lines: list[str] = [
        f"### {item.order_index}. #{poem.number} — {pos.display_name}（{pos.format_position_compact()}）",
        "",
        header_line,
        "",
    ]

    mismatch_note = pos.format_mismatch_note()
    if mismatch_note:
        lines.append(f"> {mismatch_note}")
        lines.append("")

    # 2. 確認ポイント（具体的な問い）
    lines.append("#### 確認ポイント")
    lines.append(f"- **確認する問い**: {item.question_prompt}")
    for detail in item.check_details:
        lines.append(f"- {detail}")
    lines.append("")

    # 3. 当該歌の全情報（省略なし）
    lines.append("#### 当該歌の全情報（省略なし）")
    lines.append(f"- **歌番号**: `#{poem.number}`（NIJL原番号 `{poem.number_raw}`"
                 + (f" / 日文研 `#{poem.nb_number}`" if poem.nb_number is not None else "")
                 + "）")
    lines.append(f"- **補正後の巻・位置**: {pos.format_position_long()}")
    lines.append(
        f"- **作者（NIJL原表記）**: {_format_field_value(poem.author, '（空欄）')}"
    )
    lines.append(
        f"- **詞書（全文）**: {_format_field_value(poem.kotobagaki, '（なし）')}"
    )
    lines.append(f"- **和歌本文（`waka_display` 全文）**: {poem.waka_display}")
    lines.append(
        f"- **左注（全文）**: {_format_field_value(poem.notes, '（なし）')}"
    )
    lines.append("")

    # 4. 岩波文庫での特定用コンテキスト（前後各1首）
    lines.append("#### 岩波文庫での特定用コンテキスト（前後各1首）")
    lines.extend(_render_neighbor_block("直前歌", item.prev_poem, poem.number - 1))
    lines.extend(_render_neighbor_block("直後歌", item.next_poem, poem.number + 1))
    lines.append("")

    # 5. 記入欄
    lines.append("#### 記入欄")
    lines.append("- 岩波文庫確認結果: ")
    lines.append("")
    lines.append("---")
    lines.append("")
    return lines


def render_checklist_markdown(dataset: ChecklistDataset) -> str:
    """Render the complete Markdown document for the Iwanami Bunko checklist."""
    lines: list[str] = [
        f"# 玉葉和歌集 岩波文庫 原本確認チェックリスト（全{len(dataset.items)}首）",
        "",
        "## 概要・凡例",
        f"- **参照データ（読み取り専用）**: `{dataset.nijl_path}`（本編 {dataset.total_honka}首） / `{dataset.nichibunken_path}`（日文研アラインメント済 {dataset.aligned_honka}首）",
        (
            f"- **確認対象（全{len(dataset.items)}首・重複なし・歌番号昇順）**: "
            f"`■` 欠字 {dataset.missing_char_poem_count}首（{dataset.missing_char_unique_pattern_count}種） / "
            f"`author` 空文字・区分C {dataset.empty_author_c_count}首 / "
            f"詞書内 `＋＋` 要確認 {dataset.kotobagaki_odoriji_count}首"
        ),
        (
            f"- **巻・部立の補正**: NIJL正本データに存在する全{dataset.volume_boundary_correction_count}か所の巻境界1首ズレを、"
            "日文研データ（`異同資料句番号` 経由のアラインメント）の巻・部立区分に補正して出力しています"
            "（例: `#1104` はNIJLの `旅歌` ではなく補正後の `巻七：賀歌` 末尾・67首中67首目として記載）。"
        ),
        (
            "- **巻内位置の目安**: 岩波文庫には歌番号が振られていないため、"
            "各巻における補正後の順位と割合（例: `135首中 16首目・約12%`）および前後各1首の全文を併記しています。"
            "なお、`巻二十：神祇歌` の総数74首は日文研・国歌大観準拠（NIJL別巻 `#2801`＝日文研 `#2800` を含む）です。"
        ),
        "",
    ]

    lines.extend(_render_index_table(dataset.items))
    lines.append("## 各首詳細チェックリスト（歌番号昇順）")
    lines.append("")

    for item in dataset.items:
        lines.extend(_render_detail_block(item))

    return "\n".join(lines).rstrip() + "\n"


def write_checklist_file(markdown_text: str, output_path: Path) -> int:
    """Atomically write Markdown output to `output_path` and return byte size."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        encoded = markdown_text.encode("utf-8")
        tmp_path.write_bytes(encoded)
        tmp_path.replace(output_path)
        return len(encoded)
    except OSError as exc:
        raise ChecklistGenerationError(
            f"チェックリストファイルの書き出しに失敗しました ({output_path}): {exc}"
        ) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the Iwanami Bunko verification checklist Markdown "
            "for the 21 Gyokuyoshu poems."
        )
    )
    parser.add_argument(
        "--nijl",
        type=Path,
        default=DEFAULT_NIJL_PATH,
        help=f"Path to read-only NIJL JSON (default: {DEFAULT_NIJL_PATH})",
    )
    parser.add_argument(
        "--nichibunken",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"Path to cached Nichibunken HTML (default: {DEFAULT_CACHE_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output Markdown file path (default: {DEFAULT_OUTPUT_PATH})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        dataset = build_checklist_dataset(
            nijl_path=args.nijl,
            nichibunken_path=args.nichibunken,
            strict_validate_targets=True,
        )
        markdown_text = render_checklist_markdown(dataset)
        byte_size = write_checklist_file(markdown_text, args.output)
    except ChecklistGenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Generated Iwanami checklist ({len(dataset.items)} poems, "
        f"{dataset.volume_boundary_correction_count} volume boundary corrections): "
        f"{args.output} ({byte_size:,} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
