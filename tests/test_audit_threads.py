#!/usr/bin/env python3
"""Unit tests for the Gyokuyoshu thread audit modules."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nichibunken_parser import (  # noqa: E402
    NichibunkenDataset,
    NichibunkenEntry,
    NichibunkenParseSummary,
)
from thread_audit_models import (  # noqa: E402
    PoemRecord,
    ThreadAuditError,
)
from thread_classifier import (  # noqa: E402
    CAT2_KOTO_QUOTED_NO_WORD,
    CAT2_KOTO_QUOTED_RETURN,
    CAT2_NOTES_QUOTED_RETURN,
    CAT3_AUX_SEND_DIFF_AUTHOR,
    CAT3_MID_REPLY_PROSE,
    CAT3_NON_REPLY_FALSE_HIT,
    CAT3_POST_RETURN_CUE,
    CAT3_VOLUME_BOUNDARY_CROSS,
    audit_threads,
)
from thread_corpus import (  # noqa: E402
    build_honka_records,
    extract_notes_text,
    load_honka_corpus,
    load_keep_empty_author_numbers,
)
from thread_report import render_audit_report, write_audit_report  # noqa: E402


def _make_poem(
    number: int,
    *,
    volume: str = "玉葉和歌集巻第一",
    category: str = "春歌上",
    raw_volume: str | None = None,
    raw_category: str | None = None,
    author: str = "作者A",
    kotobagaki: str = "",
    waka_display: str = "あしひきの 山鳥の尾の しだり尾の ながながし夜を ひとりかもねむ",
    notes_text: str = "",
) -> PoemRecord:
    rv = raw_volume if raw_volume is not None else volume
    rc = raw_category if raw_category is not None else category
    return PoemRecord(
        number=number,
        raw_volume=rv,
        raw_category=rc,
        volume=volume,
        category=category,
        volume_corrected=(rv != volume or rc != category),
        raw_author=author,
        author=author,
        author_inherited=False,
        kotobagaki=kotobagaki,
        waka_display=waka_display,
        notes_text=notes_text,
        has_notes=bool(notes_text),
    )


def _make_nb_dataset(entries: list[NichibunkenEntry]) -> NichibunkenDataset:
    by_num = {e.number: e for e in entries}
    by_alt = {e.alt_number: e for e in entries if e.alt_number is not None}
    summary = NichibunkenParseSummary(
        encoding="utf-8",
        meta_charset="utf-8",
        byte_size=100,
        total_entries=len(entries),
        min_number=min(by_num) if by_num else None,
        max_number=max(by_num) if by_num else None,
        missing_numbers=(),
        duplicate_numbers=(),
        section_ranges=(),
        alt_number_count=len(by_alt),
        no_alt_number_count=len(entries) - len(by_alt),
        author_code_999_count=0,
        author_code_000_count=0,
    )
    return NichibunkenDataset(
        source_path=Path("dummy.html"),
        entries=tuple(entries),
        summary=summary,
        by_number=by_num,
        by_alt_number=by_alt,
    )


class TestThreadCorpus(unittest.TestCase):
    def test_extract_notes_text_variants(self) -> None:
        self.assertEqual(extract_notes_text(None), "")
        self.assertEqual(extract_notes_text({"左注原表記": ["一行目", "二行目"]}), "一行目 二行目")
        self.assertEqual(extract_notes_text({"左注原表記": "単一文字列"}), "単一文字列")
        self.assertEqual(extract_notes_text("直接文字列"), "直接文字列")

    def test_volume_correction_and_author_resolution(self) -> None:
        raw = [
            {
                "number": 665,
                "volume": "玉葉和歌集巻第五",
                "category": "秋歌下",
                "author": "作者665",
                "kotobagaki": "秋歌",
                "waka_display": "歌665",
                "notes": None,
            },
            {
                "number": 1608,
                "volume": "玉葉和歌集巻第十一",
                "category": "恋歌三",
                "author": "女御徽子女王",
                "kotobagaki": "天暦の御門、忘れぬるか、とのたまはせたりけれは",
                "waka_display": "歌1608",
                "notes": None,
            },
            {
                "number": 1609,
                "volume": "玉葉和歌集巻第十二",
                "category": "恋歌四",
                "author": "天暦御製",
                "kotobagaki": "御返し",
                "waka_display": "歌1609",
                "notes": None,
            },
            {
                "number": 1610,
                "volume": "玉葉和歌集巻第十二",
                "category": "恋歌四",
                "author": "",
                "kotobagaki": "おなし心を",
                "waka_display": "歌1610",
                "notes": None,
            },
            {
                "number": 2338,
                "volume": "玉葉和歌集巻第十七",
                "category": "雑歌四",
                "author": "",
                "kotobagaki": "夢歌",
                "waka_display": "歌2338",
                "notes": None,
            },
            {
                "number": 2618,
                "volume": "玉葉和歌集巻第十九",
                "category": "釈教歌",
                "author": "",
                "kotobagaki": "",
                "waka_display": "歌2618",
                "notes": {"左注原表記": ["阿弥陀如来御歌"]},
            },
            {
                "number": 2801,
                "volume": "（別巻）",
                "category": "別巻",
                "author": "除外",
                "kotobagaki": "",
                "waka_display": "別巻歌",
                "notes": None,
            },
        ]

        nb_entries = [
            NichibunkenEntry(
                number=2801,
                number_raw="02801",
                section_id="i016-021",
                section_title="玉葉集　異本歌",
                anchor_id="a1",
                author_raw="作者665 (001)",
                author_name="作者665",
                author_code="001",
                waka_kana="うた",
                waka_clauses=("うた",),
                alt_number=665,
                alt_number_raw="00665",
            ),
            NichibunkenEntry(
                number=1608,
                number_raw="01608",
                section_id="i016-011",
                section_title="玉葉集　巻十一：恋三",
                anchor_id="a2",
                author_raw="天暦御製 (002)",
                author_name="天暦御製",
                author_code="002",
                waka_kana="うた",
                waka_clauses=("うた",),
                alt_number=1609,
                alt_number_raw="01609",
            ),
        ]
        nb_ds = _make_nb_dataset(nb_entries)
        recs = build_honka_records(
            raw_records=raw,
            nb_dataset=nb_ds,
            keep_empty_authors=frozenset({2338}),
            expected_count=6,
        )
        by_num = {r.number: r for r in recs}

        # #665 must stay in 巻第五 秋歌下 despite NB 異本歌
        self.assertEqual(by_num[665].volume, "玉葉和歌集巻第五")
        self.assertFalse(by_num[665].volume_corrected)

        # #1609 must be corrected to 巻第十一 恋歌三
        self.assertEqual(by_num[1609].volume, "玉葉和歌集巻第十一")
        self.assertEqual(by_num[1609].category, "恋歌三")
        self.assertTrue(by_num[1609].volume_corrected)

        # #1610 inherits 天暦御製, #2338 and #2618 remain empty
        self.assertEqual(by_num[1610].author, "天暦御製")
        self.assertTrue(by_num[1610].author_inherited)
        self.assertEqual(by_num[2338].author, "")
        self.assertEqual(by_num[2618].author, "")
        self.assertTrue(by_num[2618].has_notes)

    def test_error_handling_missing_and_invalid_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing = tmp / "nope.json"
            with self.assertRaises(ThreadAuditError):
                load_keep_empty_author_numbers(missing)
            with self.assertRaises(ThreadAuditError):
                load_honka_corpus(
                    nijl_path=missing,
                    overrides_path=missing,
                    nb_cache_path=missing,
                )

            bad_json = tmp / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ThreadAuditError):
                load_keep_empty_author_numbers(bad_json)

            bad_root = tmp / "list.json"
            bad_root.write_text(json.dumps(["wrong"]), encoding="utf-8")
            with self.assertRaises(ThreadAuditError):
                load_keep_empty_author_numbers(bad_root)


class TestThreadClassifier(unittest.TestCase):
    def test_cat1_chains_two_three_four_and_pool_math(self) -> None:
        poems = [
            # Standalone #1
            _make_poem(1, author="貫之", kotobagaki="春たつ日よめる"),
            # 2-poem pair #2 -> #3
            _make_poem(2, author="経盛", kotobagaki="よみてつかはしける"),
            _make_poem(3, author="公通", kotobagaki="返し"),
            # 3-poem chain #4 -> #5 -> #6 (with notes on #5!)
            _make_poem(4, author="為家", kotobagaki="女につかはしける"),
            _make_poem(5, author="阿仏", kotobagaki="返し", notes_text="左注テスト"),
            _make_poem(6, author="為家", kotobagaki="又返し"),
            # 4-poem chain #7 -> #8 -> #9 -> #10
            _make_poem(7, author="西行", kotobagaki="大原へつかはしける"),
            _make_poem(8, author="寂然", kotobagaki="此返事に、又読てつかはすとて"),
            _make_poem(9, author="西行", kotobagaki="此歌をきゝて"),
            _make_poem(10, author="寂然", kotobagaki="御かへし、そへて"),
        ]
        res = audit_threads(poems, Path("a"), Path("b"), Path("c"))
        s = res.stats

        self.assertEqual(s.total_honka, 10)
        self.assertEqual(s.cat1_thread_count, 3)
        self.assertEqual(s.cat1_poem_count, 9)
        self.assertEqual(s.cat1_child_poem_count, 6)
        self.assertEqual(s.chain_len_2_count, 1)
        self.assertEqual(s.chain_len_3_count, 1)
        self.assertEqual(s.chain_len_4plus_count, 1)
        # Standalone=1, parent=3 -> lottery pool = 1 + 3 = 4 = 10 - 6
        self.assertEqual(s.standalone_pool_count, 1)
        self.assertEqual(s.lottery_pool_count, 4)
        # Notes conflict detected on #5
        self.assertEqual(s.cat1_notes_conflict_count, 1)
        self.assertEqual(res.cat1_threads[1].notes_poem_numbers, (5,))

    def test_cat2_standalone_quoted_and_non_exchange_exclusion(self) -> None:
        poems = [
            _make_poem(10, author="肥後", kotobagaki="ある人の頼むへくもあらぬ"),
            # 2-A: #1569-style kotobagaki with quoted waka + 返しに
            _make_poem(
                11,
                author="小馬命婦",
                kotobagaki="伊勢にくたり侍けるおとこの、／とふ事は／たえ＋＋なるを／と申侍ける返しに",
            ),
            # 2-B: notes with quoted waka
            _make_poem(
                12,
                author="",
                kotobagaki="",
                notes_text="ある人、／見るたひに／袖をぬらして／とよみて侍ける御返しとて夢に見えけるとなん",
            ),
            # 2-C: kotobagaki with quoted waka without return word
            _make_poem(
                13,
                author="鏡王女",
                kotobagaki="天智天皇より、／いもかあたり／たえすも見んと／と侍けれは",
            ),
            # Non-exchange topic quote
            _make_poem(
                14,
                author="為子",
                kotobagaki="万葉集歌の一句を題にて人々歌つかうまつりけるに、／かくれぬ程に／",
            ),
        ]
        res = audit_threads(poems, Path("a"), Path("b"), Path("c"))
        self.assertEqual(res.stats.cat1_thread_count, 0)
        self.assertEqual(res.stats.cat2_count, 3)
        subtypes = {c.poem.number: c.subtype for c in res.cat2_candidates}
        self.assertEqual(subtypes[11], CAT2_KOTO_QUOTED_RETURN)
        self.assertEqual(subtypes[12], CAT2_NOTES_QUOTED_RETURN)
        self.assertEqual(subtypes[13], CAT2_KOTO_QUOTED_NO_WORD)
        self.assertEqual([p.number for p in res.non_exchange_quote_poems], [14])

    def test_cat3_subtypes_and_boundary_demotion(self) -> None:
        poems = [
            _make_poem(1, author="季経", kotobagaki="歌合に恋の心を"),
            # 3-A mid-sentence 返事 AND also parent of #3 (Cat 1)
            _make_poem(
                2,
                author="資盛",
                kotobagaki="女のもとより、常に夢になんみゆる、と申て侍ける返事に",
            ),
            _make_poem(3, author="右京大夫", kotobagaki="返し"),
            # 3-C follows Cat 1 reply tail #3 with おなし
            _make_poem(4, author="別作者", kotobagaki="おなし比、世をそむきてよめる"),
            # 3-B non-reply false hit (みやつかへし)
            _make_poem(5, author="西行", kotobagaki="ある所にみやつかへし侍ける人"),
            # 3-D personal send verb -> diff author with けれは ending
            _make_poem(6, author="実方", kotobagaki="女につかはしける"),
            _make_poem(7, author="宣旨", kotobagaki="人のもとより申侍けれは"),
            # 3-E explicit 返し crossing a corrected volume boundary
            _make_poem(
                8,
                volume="玉葉和歌集巻第一",
                category="春歌上",
                author="贈者",
                kotobagaki="花につけてつかはしける",
            ),
            _make_poem(
                9,
                volume="玉葉和歌集巻第二",
                category="春歌下",
                author="返者",
                kotobagaki="返し",
            ),
        ]
        res = audit_threads(poems, Path("a"), Path("b"), Path("c"))

        # Only #2 -> #3 is Cat 1 (#8 -> #9 demoted due to corrected boundary)
        self.assertEqual(res.stats.cat1_thread_count, 1)
        self.assertEqual([p.number for p in res.cat1_threads[0].poems], [2, 3])

        cat3_by_num = {c.poem.number: c for c in res.cat3_candidates}
        self.assertEqual(cat3_by_num[2].subtype, CAT3_MID_REPLY_PROSE)
        self.assertTrue(cat3_by_num[2].is_cat1_parent)
        self.assertEqual(cat3_by_num[4].subtype, CAT3_POST_RETURN_CUE)
        self.assertEqual(cat3_by_num[5].subtype, CAT3_NON_REPLY_FALSE_HIT)
        self.assertEqual(cat3_by_num[7].subtype, CAT3_AUX_SEND_DIFF_AUTHOR)
        self.assertEqual(cat3_by_num[9].subtype, CAT3_VOLUME_BOUNDARY_CROSS)
        self.assertTrue(cat3_by_num[9].crosses_corrected_volume)

    def test_empty_poems_raises_error(self) -> None:
        with self.assertRaises(ThreadAuditError):
            audit_threads([], Path("a"), Path("b"), Path("c"))

    def test_report_rendering_and_write(self) -> None:
        poems = [
            _make_poem(
                1608,
                volume="玉葉和歌集巻第十一",
                category="恋歌三",
                author="女御徽子女王",
                kotobagaki="天暦の御門、忘れぬるか、とのたまはせたりけれは",
            ),
            _make_poem(
                1609,
                raw_volume="玉葉和歌集巻第十二",
                raw_category="恋歌四",
                volume="玉葉和歌集巻第十一",
                category="恋歌三",
                author="天暦御製",
                kotobagaki="御返し",
            ),
        ]
        res = audit_threads(poems, Path("data/gyokuyoshu.json"), Path("ov.json"), Path("nb.html"))
        md = render_audit_report(res)
        self.assertIn("# 玉葉和歌集 贈答歌・返歌スレッド監査レポート", md)
        self.assertIn("#1608", md)
        self.assertIn("#1609", md)
        self.assertIn("巻境界補正により同一巻内へ解消", md)
        self.assertIn("抽選プール", md)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.md"
            written = write_audit_report(md, out_path)
            self.assertEqual(written, out_path)
            self.assertEqual(out_path.read_text(encoding="utf-8"), md)


if __name__ == "__main__":
    unittest.main()
