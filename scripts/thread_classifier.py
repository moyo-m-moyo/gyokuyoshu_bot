#!/usr/bin/env python3
"""Scan, classify, and chain Gyokuyoshu reply/response threads across all 2,800 poems."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Final, Sequence

from thread_audit_models import (
    GrayCandidate,
    PoemRecord,
    PoolImpactStats,
    RE_AUX_FOLLOWING_CUE,
    RE_CAT1_ANAPHORIC_START,
    RE_CAT1_RETURN_EXACT,
    RE_CAT1_RETURN_WITH_NOTE,
    RE_EXPLICIT_RETURN_WORD,
    RE_FORMAL_SUBMISSION,
    RE_MID_REPLY_NOUN,
    RE_NON_EXCHANGE_QUOTE_TOPIC,
    RE_NON_REPLY_FALSE_HIT,
    RE_PERSONAL_SEND_VERB,
    RE_POST_RETURN_CHAIN_CUE,
    RE_QUOTED_WAKA,
    RE_RESPONSE_CHORUS_WORD,
    StandaloneReturnCandidate,
    ThreadAuditError,
    ThreadAuditResult,
    ThreadGroup,
    VolumeBoundaryAuditRow,
)

# Subtype labels for Category 2
CAT2_KOTO_QUOTED_RETURN: Final[str] = "2-A: 詞書内贈歌引用型（／区切り・返歌語あり）"
CAT2_NOTES_QUOTED_RETURN: Final[str] = "2-B: 左注内贈歌引用型（／区切り）"
CAT2_KOTO_QUOTED_NO_WORD: Final[str] = "2-C: 詞書内贈歌引用型（／区切り・返歌語なし応答）"

# Subtype labels for Category 3
CAT3_MID_REPLY_PROSE: Final[str] = "3-A: 詞書中「返事／御返事」含有（／引用なし・文脈確認）"
CAT3_NON_REPLY_FALSE_HIT: Final[str] = "3-B: 非返歌用法ヒット（宮仕へし・物品返却・会話応答等の誤検知確認）"
CAT3_POST_RETURN_CUE: Final[str] = "3-C: 区分1返歌直後の「又／おなし／同し」含有歌（3首以上連環確認）"
CAT3_AUX_SEND_DIFF_AUTHOR: Final[str] = "3-D: 贈答動詞直後の別作者・応答文脈候補（漏れ防止補助チェック）"
CAT3_VOLUME_BOUNDARY_CROSS: Final[str] = "3-E: 補正後の巻境界をまたぐ返歌・応答候補"


def _collect_signal_matches(text: str) -> list[str]:
    """Return deduplicated list of matched return/response tokens in `text`."""
    found: list[str] = []
    for pattern in (RE_EXPLICIT_RETURN_WORD, RE_RESPONSE_CHORUS_WORD):
        for match in pattern.finditer(text):
            token = match.group(0)
            if token not in found:
                found.append(token)
    return found


def _extract_quoted_excerpt(text: str) -> str:
    """Extract the slash-delimited quoted waka fragment from `text`."""
    first = text.find("／")
    last = text.rfind("／")
    if first == -1 or last <= first:
        return ""
    return text[first : last + 1]


def _detect_cat1_rule(poem: PoemRecord) -> str | None:
    """Check if `poem` matches an unambiguous Category 1 head-of-kotobagaki rule."""
    koto = poem.kotobagaki
    if not koto:
        return None
    if RE_CAT1_RETURN_EXACT.match(koto):
        return f"先頭返歌語（単独: `{koto}`）"
    if RE_CAT1_RETURN_WITH_NOTE.match(koto):
        head = koto.split("、", 1)[0]
        return f"先頭返歌語＋補足句（`{head}、…`）"
    anaph_match = RE_CAT1_ANAPHORIC_START.match(koto)
    if anaph_match:
        return f"前歌指示応答先頭語（`{anaph_match.group(0)}`）"
    return None


def _crosses_corrected_volume(prev_poem: PoemRecord, curr_poem: PoemRecord) -> bool:
    return (prev_poem.volume, prev_poem.category) != (
        curr_poem.volume,
        curr_poem.category,
    )


def _crosses_raw_volume(prev_poem: PoemRecord, curr_poem: PoemRecord) -> bool:
    return (prev_poem.raw_volume, prev_poem.raw_category) != (
        curr_poem.raw_volume,
        curr_poem.raw_category,
    )


def audit_threads(
    poems: Sequence[PoemRecord],
    nijl_path: Path,
    overrides_path: Path,
    nb_cache_path: Path,
) -> ThreadAuditResult:
    """Run full thread extraction, standalone separation, and impact analysis."""
    if not poems:
        raise ThreadAuditError("監査対象の和歌リストが空です")

    poem_list = list(poems)

    # Pass 1: Identify Category 1 edges `(prev_idx -> curr_idx)` and boundary-crossing demotions.
    cat1_edge_rules: dict[int, str] = {}  # child_idx -> rule
    demoted_boundary_indices: dict[int, str] = {}

    for idx in range(1, len(poem_list)):
        curr = poem_list[idx]
        prev = poem_list[idx - 1]
        rule = _detect_cat1_rule(curr)
        if rule is None:
            continue
        if _crosses_corrected_volume(prev, curr):
            demoted_boundary_indices[idx] = rule
        else:
            cat1_edge_rules[idx] = rule

    # Group contiguous edges into chains of length >= 2 (supports 2, 3, 4+ chains).
    cat1_threads: list[ThreadGroup] = []
    cat1_child_indices: set[int] = set(cat1_edge_rules.keys())
    cat1_parent_indices: set[int] = set()
    cat1_tail_indices: set[int] = set()

    idx = 0
    thread_seq = 0
    while idx < len(poem_list):
        if (idx + 1) in cat1_edge_rules and idx not in cat1_edge_rules:
            chain_indices = [idx]
            rules: list[str] = []
            cursor = idx + 1
            while cursor in cat1_edge_rules:
                chain_indices.append(cursor)
                rules.append(cat1_edge_rules[cursor])
                cursor += 1

            chain_poems = tuple(poem_list[i] for i in chain_indices)
            cat1_parent_indices.add(chain_indices[0])
            cat1_tail_indices.add(chain_indices[-1])

            raw_cross = any(
                _crosses_raw_volume(chain_poems[j], chain_poems[j + 1])
                for j in range(len(chain_poems) - 1)
            )
            corr_cross = any(
                _crosses_corrected_volume(chain_poems[j], chain_poems[j + 1])
                for j in range(len(chain_poems) - 1)
            )
            notes_nums = tuple(p.number for p in chain_poems if p.has_notes)
            empty_auth_nums = tuple(p.number for p in chain_poems if not p.author)

            remarks: list[str] = []
            if raw_cross and not corr_cross:
                remarks.append(
                    "NIJL元データでは巻境界またぎだったが巻境界補正により同一巻内へ解消"
                )
            if notes_nums:
                nums_str = ", ".join(f"#{n}" for n in notes_nums)
                remarks.append(f"左注（notes）保有歌あり: {nums_str}（リプライ順序要注意）")
            if empty_auth_nums:
                nums_str = ", ".join(f"#{n}" for n in empty_auth_nums)
                remarks.append(f"作者空欄維持（夢歌・託宣歌）あり: {nums_str}")
            if RE_MID_REPLY_NOUN.search(chain_poems[0].kotobagaki):
                remarks.append(
                    f"親歌 #{chain_poems[0].number} 自体は別消息への返事だが直前歌とは独立し次歌の親歌となる"
                )
            elif RE_NON_REPLY_FALSE_HIT.search(chain_poems[0].kotobagaki):
                remarks.append(
                    f"親歌 #{chain_poems[0].number} 詞書の「返し」は物品返却用法（直前歌とは非接続）"
                )

            thread_seq += 1
            cat1_threads.append(
                ThreadGroup(
                    thread_id=f"T{thread_seq:02d}",
                    poems=chain_poems,
                    match_rules=tuple(rules),
                    raw_volume_boundary_crossed=raw_cross,
                    corrected_volume_boundary_crossed=corr_cross,
                    notes_poem_numbers=notes_nums,
                    empty_author_poem_numbers=empty_auth_nums,
                    remark="／".join(remarks) if remarks else "確実な贈答ペア（同一巻内）",
                )
            )
            idx = cursor
        else:
            idx += 1

    # Pass 2: Classify Category 2 (Standalone returns) and Category 3 (Gray candidates).
    cat2_candidates: list[StandaloneReturnCandidate] = []
    cat3_candidates: list[GrayCandidate] = []
    non_exchange_quote_poems: list[PoemRecord] = []

    classified_cat2_indices: set[int] = set()
    classified_cat3_indices: set[int] = set()
    aux_personal_send_diff_author_total = 0

    for idx, curr in enumerate(poem_list):
        prev = poem_list[idx - 1] if idx > 0 else None

        # Skip Category 1 children (already bound to their parent in a confirmed thread).
        if idx in cat1_child_indices:
            continue

        is_cat1_parent = idx in cat1_parent_indices
        crosses_corr = _crosses_corrected_volume(prev, curr) if prev else False
        crosses_raw = _crosses_raw_volume(prev, curr) if prev else False

        # 3-E: Demoted Cat 1 candidate crossing corrected volume boundary.
        if idx in demoted_boundary_indices:
            cat3_candidates.append(
                GrayCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT3_VOLUME_BOUNDARY_CROSS,
                    matched_signals=(demoted_boundary_indices[idx],),
                    crosses_corrected_volume=True,
                    crosses_raw_volume=crosses_raw,
                    is_cat1_parent=is_cat1_parent,
                    remark="明確返歌語だが補正後の巻境界をまたぐため自動結合せず目視確認対象",
                )
            )
            classified_cat3_indices.add(idx)
            continue

        koto = curr.kotobagaki
        notes = curr.notes_text
        koto_has_quote = bool(RE_QUOTED_WAKA.search(koto))
        notes_has_quote = bool(RE_QUOTED_WAKA.search(notes))
        koto_signals = _collect_signal_matches(koto)
        notes_signals = _collect_signal_matches(notes)

        # Category 2-A: Kotobagaki quotes waka (`／`) + return/response word
        if koto_has_quote and koto_signals and not RE_NON_EXCHANGE_QUOTE_TOPIC.search(koto):
            cat2_candidates.append(
                StandaloneReturnCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT2_KOTO_QUOTED_RETURN,
                    matched_signals=tuple(koto_signals),
                    quoted_excerpt=_extract_quoted_excerpt(koto),
                    remark="詞書内に贈歌を直接引用しており直前歌とは無関係に1首で完結",
                )
            )
            classified_cat2_indices.add(idx)
            continue

        # Category 2-B: Notes quotes waka (`／`) (divine reply / oracle with quoted waka)
        if notes_has_quote:
            sigs = tuple(notes_signals) if notes_signals else ("左注内贈歌引用（神託応答）",)
            cat2_candidates.append(
                StandaloneReturnCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT2_NOTES_QUOTED_RETURN,
                    matched_signals=sigs,
                    quoted_excerpt=_extract_quoted_excerpt(notes),
                    remark="左注内に祈願歌を直接引用した霊夢・神託返歌（単独完結・左注リプライ対象）",
                )
            )
            classified_cat2_indices.add(idx)
            continue

        # Category 2-C: Kotobagaki quotes waka (`／`) without explicit return word (exchange reply)
        if koto_has_quote:
            if RE_NON_EXCHANGE_QUOTE_TOPIC.search(koto):
                non_exchange_quote_poems.append(curr)
            else:
                cat2_candidates.append(
                    StandaloneReturnCandidate(
                        poem=curr,
                        prev_poem=prev,
                        subtype=CAT2_KOTO_QUOTED_NO_WORD,
                        matched_signals=("詞書内贈歌引用（返歌語なし）",),
                        quoted_excerpt=_extract_quoted_excerpt(koto),
                        remark="返歌語はないが詞書内に相手歌を直接引用して応答する単独完結歌",
                    )
                )
                classified_cat2_indices.add(idx)
                continue

        # Category 3-A: Mid-sentence `返事` / `御返事` / `かへりこと` without `/` waka quote
        if RE_MID_REPLY_NOUN.search(koto):
            remark = "詞書中に散文消息への返事と記されており直前歌と別文脈（単独完結見込み・目視確認）"
            if is_cat1_parent:
                remark += f" ※なお次歌 #{poem_list[idx + 1].number} の親歌（区分1）"
            cat3_candidates.append(
                GrayCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT3_MID_REPLY_PROSE,
                    matched_signals=tuple(koto_signals),
                    crosses_corrected_volume=crosses_corr,
                    crosses_raw_volume=crosses_raw,
                    is_cat1_parent=is_cat1_parent,
                    remark=remark,
                )
            )
            classified_cat3_indices.add(idx)
            continue

        # Category 3-B: Non-reply morphological hits (宮仕へし, 物品返却, 会話応答)
        combined_signals = koto_signals + [
            f"左注:{s}" for s in notes_signals if s not in koto_signals
        ]
        if combined_signals:
            if RE_NON_REPLY_FALSE_HIT.search(koto) or RE_NON_REPLY_FALSE_HIT.search(notes):
                remark = "非返歌用法（宮仕へし・物品返却・会話の答え等）による語形一致（結合対象外）"
                if is_cat1_parent:
                    remark += f" ※なお次歌 #{poem_list[idx + 1].number} の親歌（区分1）"
            else:
                remark = "文中に返歌・応答語を含むため前歌接続か単独完結かの目視確認対象"
            cat3_candidates.append(
                GrayCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT3_NON_REPLY_FALSE_HIT,
                    matched_signals=tuple(combined_signals),
                    crosses_corrected_volume=crosses_corr,
                    crosses_raw_volume=crosses_raw,
                    is_cat1_parent=is_cat1_parent,
                    remark=remark,
                )
            )
            classified_cat3_indices.add(idx)
            continue

        # Category 3-C: Immediately follows a Category 1 reply tail and contains 又/おなし/同し
        if (idx - 1) in cat1_tail_indices and RE_POST_RETURN_CHAIN_CUE.search(koto):
            cue_tokens = [
                tok
                for tok in ("又", "また", "おなし", "同し", "同じ")
                if tok in koto
            ]
            cat3_candidates.append(
                GrayCandidate(
                    poem=curr,
                    prev_poem=prev,
                    subtype=CAT3_POST_RETURN_CUE,
                    matched_signals=tuple(cue_tokens or ["返歌直後・継続語"]),
                    crosses_corrected_volume=crosses_corr,
                    crosses_raw_volume=crosses_raw,
                    is_cat1_parent=is_cat1_parent,
                    remark="区分1返歌の直後に位置し「又／おなし／同し」を含む（3首以上連環でないか目視確認）",
                )
            )
            classified_cat3_indices.add(idx)
            continue

        # Category 3-D: Auxiliary check — previous poem has personal send verb,
        # current poem is by a different author and has a contextual cue.
        if (
            prev is not None
            and RE_PERSONAL_SEND_VERB.search(prev.kotobagaki)
            and not RE_FORMAL_SUBMISSION.search(prev.kotobagaki)
            and prev.author != curr.author
        ):
            aux_personal_send_diff_author_total += 1
            if RE_AUX_FOLLOWING_CUE.search(koto):
                prev_verb = RE_PERSONAL_SEND_VERB.search(prev.kotobagaki)
                verb_str = prev_verb.group(0) if prev_verb else "贈答動詞"
                remark = (
                    f"前歌詞書に「{verb_str}」あり・別作者かつ文脈接続語尾のため漏れ防止確認（原則別場面）"
                )
                if is_cat1_parent:
                    remark += f" ※なお次歌 #{poem_list[idx + 1].number} の親歌（区分1）"
                cat3_candidates.append(
                    GrayCandidate(
                        poem=curr,
                        prev_poem=prev,
                        subtype=CAT3_AUX_SEND_DIFF_AUTHOR,
                        matched_signals=(f"前歌:{verb_str}", "別作者"),
                        crosses_corrected_volume=crosses_corr,
                        crosses_raw_volume=crosses_raw,
                        is_cat1_parent=is_cat1_parent,
                        remark=remark,
                    )
                )
                classified_cat3_indices.add(idx)

    # Pass 3: Audit all corrected volume boundaries explicitly.
    boundary_rows: list[VolumeBoundaryAuditRow] = []
    boundary_idx = 0
    for idx in range(1, len(poem_list)):
        prev = poem_list[idx - 1]
        curr = poem_list[idx]
        if _crosses_corrected_volume(prev, curr):
            boundary_idx += 1
            sigs = _collect_signal_matches(curr.kotobagaki) + _collect_signal_matches(
                curr.notes_text
            )
            has_sig = bool(sigs) or idx in demoted_boundary_indices
            note = (
                f"シグナルあり: {', '.join(sigs)}"
                if sigs
                else "返歌・応答シグナルなし（境界跨ぎスレッドなし）"
            )
            boundary_rows.append(
                VolumeBoundaryAuditRow(
                    boundary_index=boundary_idx,
                    prev_poem=prev,
                    curr_poem=curr,
                    has_signal=has_sig,
                    signal_note=note,
                )
            )

    # Aggregate statistics & lottery pool impact.
    total_honka = len(poem_list)
    cat1_poem_count = sum(t.chain_length for t in cat1_threads)
    cat1_child_count = sum(t.chain_length - 1 for t in cat1_threads)
    len_2 = sum(1 for t in cat1_threads if t.chain_length == 2)
    len_3 = sum(1 for t in cat1_threads if t.chain_length == 3)
    len_4plus = sum(1 for t in cat1_threads if t.chain_length >= 4)

    cat2_counter = Counter(c.subtype for c in cat2_candidates)
    cat3_counter = Counter(c.subtype for c in cat3_candidates)

    cat2_subtype_order = (
        CAT2_KOTO_QUOTED_RETURN,
        CAT2_NOTES_QUOTED_RETURN,
        CAT2_KOTO_QUOTED_NO_WORD,
    )
    cat3_subtype_order = (
        CAT3_MID_REPLY_PROSE,
        CAT3_NON_REPLY_FALSE_HIT,
        CAT3_POST_RETURN_CUE,
        CAT3_AUX_SEND_DIFF_AUTHOR,
        CAT3_VOLUME_BOUNDARY_CROSS,
    )

    stats = PoolImpactStats(
        total_honka=total_honka,
        volume_corrected_count=sum(1 for p in poem_list if p.volume_corrected),
        notes_total_count=sum(1 for p in poem_list if p.has_notes),
        cat1_thread_count=len(cat1_threads),
        cat1_poem_count=cat1_poem_count,
        cat1_child_poem_count=cat1_child_count,
        chain_len_2_count=len_2,
        chain_len_3_count=len_3,
        chain_len_4plus_count=len_4plus,
        cat1_notes_conflict_count=sum(len(t.notes_poem_numbers) for t in cat1_threads),
        cat1_empty_author_count=sum(
            len(t.empty_author_poem_numbers) for t in cat1_threads
        ),
        cat1_raw_boundary_crossed_count=sum(
            1 for t in cat1_threads if t.raw_volume_boundary_crossed
        ),
        cat1_corrected_boundary_crossed_count=sum(
            1 for t in cat1_threads if t.corrected_volume_boundary_crossed
        ),
        standalone_pool_count=total_honka - cat1_poem_count,
        lottery_pool_count=total_honka - cat1_child_count,
        cat2_count=len(cat2_candidates),
        cat2_subtype_counts=tuple(
            (st, cat2_counter.get(st, 0)) for st in cat2_subtype_order
        ),
        cat3_count=len(cat3_candidates),
        cat3_subtype_counts=tuple(
            (st, cat3_counter.get(st, 0)) for st in cat3_subtype_order
        ),
        aux_personal_send_diff_author_total=aux_personal_send_diff_author_total,
    )

    return ThreadAuditResult(
        nijl_path=nijl_path,
        overrides_path=overrides_path,
        nb_cache_path=nb_cache_path,
        stats=stats,
        cat1_threads=tuple(cat1_threads),
        cat2_candidates=tuple(cat2_candidates),
        cat3_candidates=tuple(cat3_candidates),
        non_exchange_quote_poems=tuple(non_exchange_quote_poems),
        boundary_rows=tuple(boundary_rows),
    )
