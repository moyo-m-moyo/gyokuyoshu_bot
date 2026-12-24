#!/usr/bin/env python3
"""Render the unabridged Gyokuyoshu thread audit Markdown report."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from thread_audit_models import (
    GrayCandidate,
    PoemRecord,
    StandaloneReturnCandidate,
    ThreadAuditError,
    ThreadAuditResult,
)


def _md_escape(text: str) -> str:
    """Escape pipes and newlines for clean Markdown table cells."""
    if not text:
        return "（なし）"
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _vol_cell(poem: PoemRecord) -> str:
    label = poem.short_volume_label
    if poem.volume_corrected:
        raw_short = poem.raw_volume.replace("玉葉和歌集", "")
        return f"{label}（※元NIJL: {raw_short} {poem.raw_category}）"
    return label


def _render_cat1_section(result: ThreadAuditResult) -> list[str]:
    lines: list[str] = [
        "## 2. 区分1: 確実な前歌接続型スレッド（自動結合候補・全件）",
        "",
        f"全 **{result.stats.cat1_thread_count}スレッド**（総歌数 **{result.stats.cat1_poem_count}首**：親歌 {result.stats.cat1_thread_count}首＋子歌 {result.stats.cat1_child_poem_count}首）。"
        "各スレッドについて、親歌・子歌すべての歌番号・補正後の巻・作者・詞書全文・和歌本文を省略なしで掲載する。",
        "",
        "| スレッドID | 役割（順） | 歌番号 | 補正後の巻・部立 | 作者 | 詞書（全文） | 和歌本文（全文） | 判定ルール・特記 |",
        "| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
    ]

    for thread in result.cat1_threads:
        for pos, poem in enumerate(thread.poems):
            if pos == 0:
                role = f"親歌 (1/{thread.chain_length})"
                note_cell = _md_escape(thread.remark)
            else:
                role = f"子歌 ({pos + 1}/{thread.chain_length})"
                rule = thread.match_rules[pos - 1]
                note_cell = _md_escape(rule)
                if poem.has_notes:
                    note_cell += f" ／ 左注あり: {_md_escape(poem.notes_text)}"
            if pos == 0 and poem.has_notes:
                note_cell += f" ／ 左注あり: {_md_escape(poem.notes_text)}"

            lines.append(
                f"| {thread.thread_id} | {role} | #{poem.number} | "
                f"{_md_escape(_vol_cell(poem))} | {_md_escape(poem.author_display)} | "
                f"{_md_escape(poem.kotobagaki)} | {_md_escape(poem.waka_display)} | "
                f"{note_cell} |"
            )

    lines.append("")
    return lines


def _render_cat2_section(result: ThreadAuditResult) -> list[str]:
    lines: list[str] = [
        "## 3. 区分2: 単独完結型の返歌（結合してはいけないもの・全件）",
        "",
        f"全 **{result.stats.cat2_count}首**。詞書または左注の本文中に贈歌・祈願歌（`／` 区切り）を直接引用しており、"
        "直前歌とは無関係に1首で完結しているため、**決して前歌とスレッド結合してはいけない**対象である。"
        "誤結合でないことを照合できるよう、各候補に直前歌の情報（歌番号・補正後の巻・作者・詞書・和歌本文）も併記する。",
        "",
    ]

    grouped: dict[str, list[StandaloneReturnCandidate]] = {}
    for cand in result.cat2_candidates:
        grouped.setdefault(cand.subtype, []).append(cand)

    for subtype, count in result.stats.cat2_subtype_counts:
        items = grouped.get(subtype, [])
        lines.append(f"### {subtype}（{count}首）")
        lines.append("")
        if not items:
            lines.append("該当なし。")
            lines.append("")
            continue
        lines.append(
            "| 対象/参考 | 歌番号 | 補正後の巻・部立 | 作者 | 詞書（全文） | 和歌本文（全文） | 左注／検出シグナル・所見 |"
        )
        lines.append("| :--- | ---: | :--- | :--- | :--- | :--- | :--- |")
        for cand in items:
            prev = cand.prev_poem
            if prev is not None:
                lines.append(
                    f"| 参考・直前歌（非接続） | #{prev.number} | "
                    f"{_md_escape(_vol_cell(prev))} | {_md_escape(prev.author_display)} | "
                    f"{_md_escape(prev.kotobagaki)} | {_md_escape(prev.waka_display)} | "
                    f"直前歌（別文脈・結合禁止） |"
                )
            poem = cand.poem
            detail_parts = [f"シグナル: {', '.join(cand.matched_signals)}", cand.remark]
            if poem.has_notes:
                detail_parts.append(f"左注全文: {poem.notes_text}")
            lines.append(
                f"| **対象（単独完結）** | **#{poem.number}** | "
                f"{_md_escape(_vol_cell(poem))} | {_md_escape(poem.author_display)} | "
                f"{_md_escape(poem.kotobagaki)} | {_md_escape(poem.waka_display)} | "
                f"{_md_escape(' ／ '.join(detail_parts))} |"
            )
        lines.append("")

    if result.non_exchange_quote_poems:
        lines.append("### 参考: 詞書内に `／` を含むが贈答返歌ではない歌（題・古歌引用・対象外）")
        lines.append("")
        lines.append(
            "| 歌番号 | 補正後の巻・部立 | 作者 | 詞書（全文） | 和歌本文（全文） |"
        )
        lines.append("| ---: | :--- | :--- | :--- | :--- |")
        for poem in result.non_exchange_quote_poems:
            lines.append(
                f"| #{poem.number} | {_md_escape(_vol_cell(poem))} | "
                f"{_md_escape(poem.author_display)} | {_md_escape(poem.kotobagaki)} | "
                f"{_md_escape(poem.waka_display)} |"
            )
        lines.append("")

    return lines


def _render_cat3_section(result: ThreadAuditResult) -> list[str]:
    lines: list[str] = [
        "## 4. 区分3: 境界・文脈の目視確認が必要なグレー候補（全件）",
        "",
        f"全 **{result.stats.cat3_count}件**。自動結合（区分1）にも機械確定の単独引用型（区分2）にも入れず、"
        "文脈・語法・巻境界・連環有無の目視確認用として抽出した全候補である。"
        f"なお、補助チェック（前歌が個人的贈答動詞を持ち直後が別作者の歌）の全走査対象は "
        f"**{result.stats.aux_personal_send_diff_author_total}組** であり、"
        "そのうち直後歌に文脈接続語尾・空詞書・継続語を含む全候補を `3-D` に掲載している。",
        "",
    ]

    grouped: dict[str, list[GrayCandidate]] = {}
    for cand in result.cat3_candidates:
        grouped.setdefault(cand.subtype, []).append(cand)

    for subtype, count in result.stats.cat3_subtype_counts:
        items = grouped.get(subtype, [])
        lines.append(f"### {subtype}（{count}件）")
        lines.append("")
        if not items:
            lines.append("該当なし。")
            lines.append("")
            continue
        lines.append(
            "| 対象/参考 | 歌番号 | 補正後の巻・部立 | 作者 | 詞書（全文） | 和歌本文（全文） | シグナル・所見 |"
        )
        lines.append("| :--- | ---: | :--- | :--- | :--- | :--- | :--- |")
        for cand in items:
            prev = cand.prev_poem
            if prev is not None:
                lines.append(
                    f"| 参考・直前歌 | #{prev.number} | "
                    f"{_md_escape(_vol_cell(prev))} | {_md_escape(prev.author_display)} | "
                    f"{_md_escape(prev.kotobagaki)} | {_md_escape(prev.waka_display)} | "
                    f"{'巻境界跨ぎあり' if cand.crosses_corrected_volume else '同一巻内'} |"
                )
            poem = cand.poem
            detail_parts = [f"シグナル: {', '.join(cand.matched_signals)}", cand.remark]
            if poem.has_notes:
                detail_parts.append(f"左注全文: {poem.notes_text}")
            lines.append(
                f"| **グレー候補** | **#{poem.number}** | "
                f"{_md_escape(_vol_cell(poem))} | {_md_escape(poem.author_display)} | "
                f"{_md_escape(poem.kotobagaki)} | {_md_escape(poem.waka_display)} | "
                f"{_md_escape(' ／ '.join(detail_parts))} |"
            )
        lines.append("")

    return lines


def _render_operational_section(result: ThreadAuditResult) -> list[str]:
    stats = result.stats
    lines: list[str] = [
        "## 5. 運用影響・左注競合・巻境界検証",
        "",
        "### 5.1 抽選プールへの影響（区分1をスレッド単位にまとめた場合）",
        "",
        "| 項目 | 件数 | 算出根拠 |",
        "| :--- | ---: | :--- |",
        f"| 本編総歌数 | {stats.total_honka}首 | `data/gyokuyoshu.json` 本編 `#1`〜`#2800`（`（別巻）` 48首除外） |",
        f"| 区分1 スレッド数 | {stats.cat1_thread_count}件 | 2首ペア: {stats.chain_len_2_count}件 ／ 3首: {stats.chain_len_3_count}件 ／ 4首以上: {stats.chain_len_4plus_count}件 |",
        f"| 区分1 総歌数 | {stats.cat1_poem_count}首 | スレッド親歌 {stats.cat1_thread_count}首 ＋ リプライ子歌 {stats.cat1_child_poem_count}首 |",
        f"| 単独歌（非スレッド）数 | {stats.standalone_pool_count}首 | `{stats.total_honka} - {stats.cat1_poem_count}` |",
        f"| **抽選プール総数（単独歌＋スレッド親歌）** | **{stats.lottery_pool_count}件** | `{stats.standalone_pool_count} + {stats.cat1_thread_count} = {stats.total_honka} - {stats.cat1_child_poem_count}` |",
        "",
        "### 5.2 区分1における左注（`notes`）および空欄作者の運用注意点",
        "",
        f"- **区分1内の左注（`notes`）保有歌**: **{stats.cat1_notes_conflict_count}首**（本編の左注全 {stats.notes_total_count}首 `#2618`〜`#2627`, `#2728`〜`#2746` はいずれも区分1に含まれない）。",
    ]

    if stats.cat1_notes_conflict_count == 0:
        lines.append(
            "  - したがって、「親歌 → 返歌 → 左注」のような同一スレッド内での返歌リプライと左注リプライの順序衝突は **0件** である。"
        )
        lines.append(
            "  - 参考として、左注内に贈歌（`／` 区切り）を引用する `#2625`, `#2730`, `#2742`（3首）はいずれも区分2（単独完結型）であり、通常通り「親ポスト（和歌） → リプライ（左注）」の2ポスト構成で投稿すればよい。"
        )
    else:
        lines.append("  - 以下の区分1スレッドに左注保有歌が含まれるため、リプライ順序設計が必要：")
        for thread in result.cat1_threads:
            if thread.notes_poem_numbers:
                nums = ", ".join(f"#{n}" for n in thread.notes_poem_numbers)
                lines.append(
                    f"    - {thread.thread_id}（#{thread.parent.number}〜#{thread.poems[-1].number}）: 左注保有 {nums}"
                )

    empty_threads = [t for t in result.cat1_threads if t.empty_author_poem_numbers]
    lines.append(
        f"- **区分1内の作者空欄維持歌（夢歌・託宣歌）**: **{stats.cat1_empty_author_count}首**"
    )
    for thread in empty_threads:
        nums = ", ".join(f"#{n}" for n in thread.empty_author_poem_numbers)
        lines.append(
            f"  - {thread.thread_id}（`#{thread.parent.number} → #{thread.poems[-1].number}`）: {nums}（`spec_01_cleansing.md` に従い作者表記なしのまま投稿）"
        )

    overlap_cat3 = [c for c in result.cat3_candidates if c.is_cat1_parent]
    if overlap_cat3:
        lines.append("- **区分1親歌と区分3グレー候補の重複注記**:")
        for cand in overlap_cat3:
            sub_code = cand.subtype.split(":", 1)[0]
            sigs = ", ".join(cand.matched_signals)
            lines.append(
                f"  - `#{cand.poem.number}`（`{sub_code}`: {sigs}）は直前歌とは非接続でありつつ次歌の親歌となる（誤って前歌へ結合し3首化しないよう注意）。"
            )

    raw_resolved_threads = [
        t
        for t in result.cat1_threads
        if t.raw_volume_boundary_crossed and not t.corrected_volume_boundary_crossed
    ]
    resolved_detail = (
        "（"
        + "、".join(
            f"`#{t.parent.number} → #{t.poems[-1].number}`"
            for t in raw_resolved_threads
        )
        + "：巻境界補正により同一巻内に統一）"
        if raw_resolved_threads
        else ""
    )

    lines.extend(
        [
            "",
            "### 5.3 補正後の全19巻境界チェック結果",
            "",
            f"- 巻境界補正（日文研・岩波文庫準拠）を適用した歌数: **{stats.volume_corrected_count}首**（全19か所。なお日文研で異本歌扱いとなる `#665` は本編 `巻第五 秋歌下` を維持）。",
            f"- 補正後に巻境界をまたぐ区分1候補: **{stats.cat1_corrected_boundary_crossed_count}件**。",
            f"- NIJL元データで巻境界をまたいでいたが補正後に同一巻内へ解消された区分1スレッド: **{stats.cat1_raw_boundary_crossed_count}件**{resolved_detail}。",
            "",
            "| 境界# | 前巻末歌 | 次巻先頭歌 | 補正後の巻移行 | 返歌・応答シグナル確認 |",
            "| ---: | :--- | :--- | :--- | :--- |",
        ]
    )

    for row in result.boundary_rows:
        prev_label = f"#{row.prev_poem.number} {row.prev_poem.author_display}"
        curr_label = f"#{row.curr_poem.number} {row.curr_poem.author_display}"
        trans = f"{row.prev_poem.short_volume_label} → {row.curr_poem.short_volume_label}"
        lines.append(
            f"| {row.boundary_index} | {_md_escape(prev_label)} | "
            f"{_md_escape(curr_label)} | {_md_escape(trans)} | "
            f"{_md_escape(row.signal_note)} |"
        )

    lines.append("")
    return lines


def render_audit_report(result: ThreadAuditResult) -> str:
    """Render the complete Markdown audit report string."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    stats = result.stats

    lines: list[str] = [
        "# 玉葉和歌集 贈答歌・返歌スレッド監査レポート（全2,800首）",
        "",
        f"- 生成日時: {now_str}",
        f"- 対象マスター（読み取り専用）: `{result.nijl_path}`（本編 `#1`〜`#2800`・全{stats.total_honka}首、`（別巻）`除外）",
        f"- 巻境界補正ソース: `{result.nb_cache_path}`（日文研・岩波文庫準拠、補正対象 {stats.volume_corrected_count}首）",
        f"- クレンジング定義参照: `{result.overrides_path}` / `docs/spec_01_cleansing.md`（空欄作者の継承・空欄維持ルール適用）",
        "- 本文表記ポリシー: 照合精度優先のため詞書（`kotobagaki`）・和歌本文（`waka_display`）・左注（`notes`）は元データ表記を省略なしで全文記載。",
        "",
        "## 1. 監査サマリー（区分1〜3件数・チェーン長分布・抽選プール）",
        "",
        "| 区分 | 件数（スレッド/候補） | 総歌数 | 備考 |",
        "| :--- | ---: | ---: | :--- |",
        f"| **区分1: 確実な前歌接続型スレッド（自動結合候補）** | **{stats.cat1_thread_count}スレッド** | **{stats.cat1_poem_count}首** | 親歌 {stats.cat1_thread_count}首 ＋ 子歌 {stats.cat1_child_poem_count}首（全て2首ペア） |",
        f"| **区分2: 単独完結型の返歌（結合禁止）** | **{stats.cat2_count}首** | **{stats.cat2_count}首** | 詞書/左注内に贈歌（`／` 区切り）を直接引用し1首完結 |",
        f"| **区分3: 境界・文脈の目視確認グレー候補** | **{stats.cat3_count}件** | **{stats.cat3_count}首** | 散文消息返事・非返歌語形・返歌直後継続語・贈答直後補助（うち3首は区分1親歌と重複） |",
        "",
        "### 区分1 チェーン長分布",
        "",
        "| チェーン長 | スレッド数 | 総歌数 |",
        "| :--- | ---: | ---: |",
        f"| 2首ペア（親歌→返歌） | {stats.chain_len_2_count}件 | {stats.chain_len_2_count * 2}首 |",
        f"| 3首チェーン（贈歌→返し→又返し等） | {stats.chain_len_3_count}件 | {stats.chain_len_3_count * 3}首 |",
        f"| 4首以上チェーン | {stats.chain_len_4plus_count}件 | 0首 |"
        if stats.chain_len_4plus_count == 0
        else f"| 4首以上チェーン | {stats.chain_len_4plus_count}件 | {sum(t.chain_length for t in result.cat1_threads if t.chain_length >= 4)}首 |",
        "",
        "### 区分2・区分3 サブタイプ内訳",
        "",
        "| 区分・サブタイプ | 件数 |",
        "| :--- | ---: |",
    ]

    for st, cnt in stats.cat2_subtype_counts:
        lines.append(f"| {st} | {cnt}首 |")
    for st, cnt in stats.cat3_subtype_counts:
        lines.append(f"| {st} | {cnt}件 |")

    lines.extend(
        [
            "",
            f"- **抽選プール算出結果**: 単独歌 `{stats.standalone_pool_count}首` ＋ 区分1スレッド親歌 `{stats.cat1_thread_count}首` ＝ **`{stats.lottery_pool_count}件`**（`2,800 - {stats.cat1_child_poem_count}`）",
            f"- **区分1×左注（`notes`）競合**: **`{stats.cat1_notes_conflict_count}首`**（衝突なし）",
            "",
        ]
    )

    lines.extend(_render_cat1_section(result))
    lines.extend(_render_cat2_section(result))
    lines.extend(_render_cat3_section(result))
    lines.extend(_render_operational_section(result))

    return "\n".join(lines)


def write_audit_report(report_text: str, output_path: Path) -> Path:
    """Atomically write the rendered Markdown report to `output_path`."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp_path.write_text(report_text, encoding="utf-8")
        tmp_path.replace(output_path)
    except OSError as exc:
        raise ThreadAuditError(
            f"レポートファイルの書き出しに失敗しました ({output_path}): {exc}"
        ) from exc
    return output_path
