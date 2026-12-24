#!/usr/bin/env python3
"""Comprehensive unit and full-dataset validation tests for build_clean_dataset."""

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

from build_clean_dataset import (  # noqa: E402
    BuildResult,
    build_clean_records,
    run_build_pipeline,
)
from cleansing_rules import (  # noqa: E402
    BLUESKY_MAX_CHARS,
    FORBIDDEN_CLEAN_CHARS,
    CleansingError,
    GaijiRule,
    OdorijiOverride,
    apply_gaiji_replacements,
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

NIJL_PATH = ROOT_DIR / "data/gyokuyoshu.json"
OVERRIDES_PATH = ROOT_DIR / "data/cleansing_overrides.json"
VOLUME_BOUNDARIES_PATH = ROOT_DIR / "data/volume_boundaries.json"
THREADS_PATH = ROOT_DIR / "data/threads.json"
NB_CACHE_PATH = ROOT_DIR / "data/reference/nichibunken_waka_i016.html"


class TestCleansingRulesUnit(unittest.TestCase):
    """Unit tests for pure text cleansing functions and error handling."""

    def test_strip_variant_notes_patterns(self) -> None:
        # Parenthetical `イニナシ` (#89)
        self.assertEqual(
            strip_variant_notes("＊前右近大将道綱母（＊「前」の傍「イニナシ」）"),
            "前右近大将道綱母",
        )
        # Multiple tail notes (#153)
        self.assertEqual(
            strip_variant_notes(
                "＊たか春の 雲のなかめに 暮ぬらん ＊宿かる花の ＊峰のこのもと "
                "＊１たか里のイ ＊４宿かる峰のイ ＊５花のこのもとイ"
            ),
            "たか春の 雲のなかめに 暮ぬらん 宿かる花の 峰のこのもと",
        )
        # Quoted waka tail note inside kotobagaki (#2195)
        self.assertEqual(
            strip_variant_notes(
                "松を題にて／人しれす／＊頼むときはの／そなれ松／まつことあれや／"
                "あはれかけなん／＊２頼むみきはのイ／とよみて"
            ),
            "松を題にて／人しれす／頼むときはの／そなれ松／まつことあれや／"
            "あはれかけなん／とよみて",
        )
        # Bracketed note with gaiji (#401)
        self.assertEqual(
            strip_variant_notes("＊■子内親王歌合に（＊■子内親王家歌合イ）"),
            "■子内親王歌合に",
        )

    def test_apply_gaiji_replacements_and_errors(self) -> None:
        rule = GaijiRule(
            number=401,
            field="kotobagaki",
            before="■子内親王",
            after="禖子内親王",
            source="岩波文庫",
        )
        self.assertEqual(
            apply_gaiji_replacements("■子内親王歌合に", 401, "kotobagaki", (rule,)),
            "禖子内親王歌合に",
        )
        # Unmapped missing glyph raises CleansingError
        with self.assertRaises(CleansingError):
            apply_gaiji_replacements("未定義■文字", 999, "kotobagaki", ())
        # Non-matching rule raises CleansingError
        with self.assertRaises(CleansingError):
            apply_gaiji_replacements("別の文字列", 401, "kotobagaki", (rule,))

    def test_expand_odoriji_rules_and_errors(self) -> None:
        # Pure hiragana 2-char repeat (preserving NIJL kana)
        self.assertEqual(
            expand_odoriji("おり＋＋は", 1319, "waka_display"),
            "おりおりは",
        )
        # Kanji 1-char -> `々`
        self.assertEqual(
            expand_odoriji("中＋＋に 虫の声＋＋ 花の色＋＋", 122, "waka_display"),
            "中々に 虫の声々 花の色々",
        )
        # Kanji + hiragana repeat
        self.assertEqual(
            expand_odoriji("朝な＋＋なく 今や＋＋と 絶ま＋＋に", 113, "waka_display"),
            "朝な朝ななく 今や今やと 絶ま絶まに",
        )
        # Explicit 3-char override + pure kana 2-char in same poem (#2342)
        ov = OdorijiOverride(
            number=2342,
            field="waka_display",
            before="あはれ＋＋と",
            after="あはれあはれと",
        )
        self.assertEqual(
            expand_odoriji(
                "さきたつを あはれ＋＋と いひ＋＋て とまる人なき 道そかなしき",
                2342,
                "waka_display",
                (ov,),
            ),
            "さきたつを あはれあはれと いひいひて とまる人なき 道そかなしき",
        )
        # Unhandled / standalone `＋` raises CleansingError
        with self.assertRaises(CleansingError):
            expand_odoriji("あ＋＋", 1, "waka_display")
        with self.assertRaises(CleansingError):
            expand_odoriji("あさ＋な", 1, "waka_display")

    def test_extract_raw_notes_text_and_loader_errors(self) -> None:
        self.assertIsNone(extract_raw_notes_text(None))
        self.assertEqual(
            extract_raw_notes_text({"左注原表記": ["左注テキスト"]}),
            "左注テキスト",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing = tmp / "missing.json"
            with self.assertRaises(CleansingError):
                load_raw_nijl_records(missing)
            with self.assertRaises(CleansingError):
                load_cleansing_overrides(missing)
            with self.assertRaises(CleansingError):
                load_volume_boundaries(missing)
            with self.assertRaises(CleansingError):
                load_threads_config(missing)

            bad = tmp / "bad.json"
            bad.write_text("{invalid", encoding="utf-8")
            with self.assertRaises(CleansingError):
                load_volume_boundaries(bad)

    def test_no_reference_dependency_in_production_modules(self) -> None:
        """Production build scripts must not depend on `data/reference/`."""
        for script_name in ("cleansing_rules.py", "build_clean_dataset.py"):
            source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
            self.assertNotIn("nichibunken_parser", source)
            self.assertNotIn("nichibunken_waka_i016.html", source)


class TestFullCleanDatasetBuild(unittest.TestCase):
    """End-to-end deterministic build and mandatory assertion tests on all 2,800 poems."""

    result: BuildResult
    by_number: dict[int, object]

    @classmethod
    def setUpClass(cls) -> None:
        raw_records = load_raw_nijl_records(NIJL_PATH)
        overrides = load_cleansing_overrides(OVERRIDES_PATH)
        boundaries = load_volume_boundaries(VOLUME_BOUNDARIES_PATH)
        threads = load_threads_config(THREADS_PATH)
        cls.result = build_clean_records(
            raw_records=raw_records,
            overrides=overrides,
            volume_boundaries=boundaries,
            threads=threads,
            strict_full_dataset=True,
        )
        cls.by_number = {r.number: r for r in cls.result.records}

    def test_01_total_count_and_contiguous_numbering(self) -> None:
        records = self.result.records
        self.assertEqual(len(records), 2800)
        self.assertEqual(self.result.excluded_bekkan_count, 48)
        numbers = [r.number for r in records]
        self.assertEqual(numbers, list(range(1, 2801)))
        self.assertEqual(len(set(numbers)), 2800)

    def test_02_zero_forbidden_chars_and_five_clauses(self) -> None:
        for rec in self.result.records:
            for field_val in (
                rec.author,
                rec.kotobagaki,
                rec.waka_display,
                rec.notes_text or "",
            ):
                for ch in FORBIDDEN_CLEAN_CHARS:
                    self.assertNotIn(
                        ch,
                        field_val,
                        f"Forbidden char {ch!r} remained in #{rec.number}",
                    )
            self.assertEqual(
                len(rec.waka_display.split()),
                5,
                f"Expected 5 clauses in #{rec.number}: {rec.waka_display!r}",
            )

    def test_03_all_19_volume_boundaries_corrected(self) -> None:
        expected_boundaries: dict[int, tuple[str, str]] = {
            135: ("玉葉和歌集巻第一", "春歌上"),
            292: ("玉葉和歌集巻第二", "春歌下"),
            448: ("玉葉和歌集巻第三", "夏歌"),
            628: ("玉葉和歌集巻第四", "秋歌上"),
            834: ("玉葉和歌集巻第五", "秋歌下"),
            1037: ("玉葉和歌集巻第六", "冬歌"),
            1104: ("玉葉和歌集巻第七", "賀歌"),
            1247: ("玉葉和歌集巻第八", "旅歌"),
            1362: ("玉葉和歌集巻第九", "恋歌一"),
            1487: ("玉葉和歌集巻第十", "恋歌二"),
            1609: ("玉葉和歌集巻第十一", "恋歌三"),
            1728: ("玉葉和歌集巻第十二", "恋歌四"),
            1824: ("玉葉和歌集巻第十三", "恋歌五"),
            2061: ("玉葉和歌集巻第十四", "雑歌一"),
            2182: ("玉葉和歌集巻第十五", "雑歌二"),
            2294: ("玉葉和歌集巻第十六", "雑歌三"),
            2436: ("玉葉和歌集巻第十七", "雑歌四"),
            2617: ("玉葉和歌集巻第十八", "雑歌五"),
            2727: ("玉葉和歌集巻第十九", "釈教歌"),
        }
        corrected_nums = [r.number for r in self.result.records if r.volume_corrected]
        self.assertEqual(len(corrected_nums), 19)
        self.assertEqual(set(corrected_nums), set(expected_boundaries.keys()))
        for num, (exp_vol, exp_cat) in expected_boundaries.items():
            rec = self.by_number[num]
            self.assertEqual((rec.volume, rec.category), (exp_vol, exp_cat))
            self.assertTrue(rec.volume_corrected)

    def test_04_all_25_edge_cases_exact_match(self) -> None:
        r = self.by_number

        # #16: gaiji + waka odoriji
        self.assertEqual(r[16].kotobagaki, "禖子内親王家庚申の歌合に、若草を")
        self.assertEqual(
            r[16].waka_display,
            "雪ませに むらむらみえし 若草の なへてみとりに なりにける哉",
        )

        # #47: waka 3-char odoriji exception
        self.assertEqual(
            r[47].waka_display,
            "花もまた にほはぬ比の あさなあさな なけやうくひす 春と思はん",
        )

        # #89: author `イニナシ` variant note
        self.assertEqual(r[89].author, "前右近大将道綱母")

        # #150: author gaiji
        self.assertEqual(r[150].author, "尚侍藤原頊子朝臣")

        # #153: multiple tail variant notes in waka
        self.assertEqual(
            r[153].waka_display,
            "たか春の 雲のなかめに 暮ぬらん 宿かる花の 峰のこのもと",
        )

        # #167: waka 3-char odoriji exception
        self.assertEqual(
            r[167].waka_display,
            "いかにまた またせまたせて さくら花 見る程もなく ちらんとすらん",
        )

        # #291: author variant note + waka 3-char odoriji (preserving NIJL `おしみ`)
        self.assertEqual(r[291].author, "大僧正行広")
        self.assertEqual(
            r[291].waka_display,
            "よもすから おしみおしみて あかつきの 鐘とともにや 春はつくらん",
        )

        # #401: kotobagaki variant note + gaiji combined
        self.assertEqual(r[401].kotobagaki, "禖子内親王歌合に")

        # #730: kotobagaki gaiji
        self.assertEqual(
            r[730].kotobagaki,
            "晴後青山臨牖近といふ心をよませ給うける",
        )

        # #954: author gaiji
        self.assertEqual(r[954].author, "尚侍藤原頊子朝臣")

        # #1391: explicit empty author kept
        self.assertEqual(r[1391].author, "")
        self.assertFalse(r[1391].author_inherited)

        # #1516: kotobagaki 4-char odoriji exception + thread root T20
        self.assertEqual(
            r[1516].kotobagaki,
            "宇治入道前関白のもとより、思ひいつ思ひいつとかきてつかはしたりけれは",
        )
        self.assertEqual(r[1516].thread_id, "T20")
        self.assertEqual(r[1516].thread_role, "root")
        self.assertEqual(r[1516].reply_children, (1517,))

        # #1523: consecutive empty author inherited from #1521 (`和泉式部`)
        self.assertEqual(r[1522].author, "和泉式部")
        self.assertTrue(r[1522].author_inherited)
        self.assertEqual(r[1523].author, "和泉式部")
        self.assertTrue(r[1523].author_inherited)

        # #1709: author gaiji
        self.assertEqual(r[1709].author, "尚侍藤原頊子朝臣")

        # #1757: waka 3-char odoriji exception
        self.assertEqual(
            r[1757].waka_display,
            "きゝもせす 我もきかれし 今はたゝ ひとりひとりか 世になくもかな",
        )

        # #2195: kotobagaki quoted waka with tail variant note
        self.assertEqual(
            r[2195].kotobagaki,
            "上西門院に人々参りて歌よみ侍けるに、後徳大寺左大臣松を題にて"
            "／人しれす／頼むときはの／そなれ松／まつことあれや／あはれかけなん／"
            "とよみて侍けるをみてつきの日申つかはしける",
        )

        # #2267: kotobagaki `おやおや` + waka odoriji + waka tail variant note
        self.assertEqual(
            r[2267].kotobagaki,
            "には鳥のかいこのいまたかへらぬ程に、おやのなくなりたるをあはれに思ひけるに、"
            "またすゝめの、子をうしなひておやおやなくをきゝて",
        )
        self.assertEqual(
            r[2267].waka_display,
            "とりとりの 別れの程も かなしきに すへて此世に またはかへらし",
        )

        # #2338: dream poem empty author kept + thread root T53
        self.assertEqual(r[2338].author, "")
        self.assertFalse(r[2338].author_inherited)
        self.assertEqual(r[2338].thread_id, "T53")
        self.assertEqual(r[2338].thread_role, "root")
        self.assertEqual(r[2338].reply_children, (2339,))
        self.assertTrue(r[2338].is_selectable)

        # #2342: waka 3-char exception (`あはれあはれと`) + 2-char (`いひいひて`)
        self.assertEqual(
            r[2342].waka_display,
            "さきたつを あはれあはれと いひいひて とまる人なき 道そかなしき",
        )

        # #2465: dream poem empty author kept + kotobagaki odoriji
        self.assertEqual(r[2465].author, "")
        self.assertFalse(r[2465].author_inherited)
        self.assertEqual(
            r[2465].kotobagaki,
            "小侍従、大納言三位の夢に見えて歌の事さまさま申て帰るとおほしく侍けるか、"
            "又道より文をゝこせたるとて書つけて侍ける歌",
        )

        # #2622: empty author (notes) + 2 tail notes in waka + bracketed note in notes_text
        self.assertEqual(r[2622].author, "")
        self.assertFalse(r[2622].author_inherited)
        self.assertEqual(
            r[2622].waka_display,
            "極楽へ むまれんと思ふ 心にて 南無阿弥陀仏と いふは三心",
        )
        self.assertEqual(
            r[2622].notes_text,
            "是は、石清水社にまうてゝ、念仏と往生の事を祈り申ける人の夢に、かくなんつけさせ給ける",
        )

        # #2660: consecutive + Cat-C confirmed inheritance (`前権少僧都源信`)
        self.assertEqual(r[2659].author, "前権少僧都源信")
        self.assertTrue(r[2659].author_inherited)
        self.assertEqual(r[2660].author, "前権少僧都源信")
        self.assertTrue(r[2660].author_inherited)

        # #2663: kotobagaki gaiji (`採薪及菓蓏`)
        self.assertEqual(
            r[2663].kotobagaki,
            "待賢門院中納言人々にすゝめて法華経廿八品歌よませ侍けるに、提婆品、採薪及菓蓏、随時恭敬与",
        )

        # #2741: empty author (notes) + bracketed note in notes_text
        self.assertEqual(r[2741].author, "")
        self.assertFalse(r[2741].author_inherited)
        self.assertEqual(
            r[2741].notes_text,
            "此歌は、ある人司をのそみ申て、清水寺の地主権現に祈り申けるに、しめしけるとなん",
        )

        # #2784: oracle reply empty author kept + waka odoriji + thread reply T68
        self.assertEqual(r[2784].author, "")
        self.assertFalse(r[2784].author_inherited)
        self.assertEqual(
            r[2784].waka_display,
            "しはしはも いかゝ忘れん 君をまもる 心くもらす みくまのゝ月",
        )
        self.assertEqual(r[2784].thread_id, "T68")
        self.assertEqual(r[2784].thread_role, "reply")
        self.assertEqual(r[2784].reply_to, 2783)
        self.assertEqual(r[2784].reply_children, ())
        self.assertFalse(r[2784].is_selectable)

    def test_05_author_empty_and_inherited_exact_counts(self) -> None:
        empty_authors = [r for r in self.result.records if r.author == ""]
        inherited_authors = [r for r in self.result.records if r.author_inherited]
        self.assertEqual(len(empty_authors), 33)
        self.assertEqual(len(inherited_authors), 71)
        # Verify consecutive empty pairs #2099 -> #2100 also inherited properly
        self.assertEqual(self.by_number[2099].author, "読人しらす")
        self.assertTrue(self.by_number[2099].author_inherited)
        self.assertEqual(self.by_number[2100].author, "読人しらす")
        self.assertTrue(self.by_number[2100].author_inherited)

    def test_06_threads_selectable_notes_and_boundaries(self) -> None:
        roots = [r for r in self.result.records if r.thread_role == "root"]
        replies = [r for r in self.result.records if r.thread_role == "reply"]
        selectable = [r for r in self.result.records if r.is_selectable]
        notes = [r for r in self.result.records if r.notes_text is not None]
        notes_thread_conflicts = [
            r for r in self.result.records if r.thread_id is not None and r.notes_text is not None
        ]

        self.assertEqual(len(roots), 68)
        self.assertEqual(len(replies), 68)
        self.assertEqual(len(selectable), 2732)
        self.assertEqual(len(notes), 29)
        self.assertEqual(len(notes_thread_conflicts), 0)

        # Zero volume-crossing threads (including T25 #1608 -> #1609 after correction)
        for th in self.result.threads:
            vols = {
                (self.by_number[n].volume, self.by_number[n].category) for n in th.poems
            }
            self.assertEqual(len(vols), 1, f"Thread {th.thread_id} crosses volumes: {vols}")
        self.assertEqual(self.by_number[1608].volume, "玉葉和歌集巻第十一")
        self.assertEqual(self.by_number[1609].volume, "玉葉和歌集巻第十一")
        self.assertEqual(self.by_number[1608].thread_id, "T25")
        self.assertEqual(self.by_number[1609].thread_id, "T25")

    def test_07_bluesky_300_char_constraint_all_poems_and_notes(self) -> None:
        for rec in self.result.records:
            post = format_bluesky_post(rec)
            self.assertLessEqual(
                len(post),
                BLUESKY_MAX_CHARS,
                f"Poem #{rec.number} exceeds 300 chars ({len(post)})",
            )
            if rec.notes_text is not None:
                reply = format_bluesky_note_reply(rec.notes_text)
                self.assertLessEqual(
                    len(reply),
                    BLUESKY_MAX_CHARS,
                    f"Notes for #{rec.number} exceeds 300 chars ({len(reply)})",
                )

    def test_08_deterministic_output_and_report_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out1 = tmp / "clean1.json"
            out2 = tmp / "clean2.json"
            rep1 = tmp / "report1.md"

            _, p1, sz1, sha1, wr1 = run_build_pipeline(
                nijl_path=NIJL_PATH,
                overrides_path=OVERRIDES_PATH,
                volume_boundaries_path=VOLUME_BOUNDARIES_PATH,
                threads_path=THREADS_PATH,
                output_path=out1,
                report_path=rep1,
            )
            _, p2, sz2, sha2, _ = run_build_pipeline(
                nijl_path=NIJL_PATH,
                overrides_path=OVERRIDES_PATH,
                volume_boundaries_path=VOLUME_BOUNDARIES_PATH,
                threads_path=THREADS_PATH,
                output_path=out2,
                report_path=None,
            )
            self.assertEqual(sz1, sz2)
            self.assertEqual(sha1, sha2)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

            # Verify JSON deserialization matches schema
            loaded = json.loads(p1.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded), 2800)
            self.assertEqual(loaded[0]["number"], 1)
            self.assertEqual(loaded[-1]["number"], 2800)

            assert wr1 is not None
            report_text = wr1.read_text(encoding="utf-8")
            self.assertIn("全アサーション検証サマリー", report_text)
            self.assertIn("最長Blueskyポスト上位10首", report_text)
            self.assertNotIn("**FAIL**", report_text)


@unittest.skipUnless(
    NB_CACHE_PATH.exists(),
    "Optional local Nichibunken cache not present",
)
class TestOptionalNichibunkenCrosscheck(unittest.TestCase):
    """Cross-check static definitions & odoriji against local Nichibunken HTML when available."""

    def test_static_volume_boundaries_and_threads_match_nichibunken(self) -> None:
        from crosscheck_nichibunken import (
            crosscheck_odoriji,
            load_nijl_records,
            verify_alignment,
        )
        from nichibunken_parser import load_nichibunken_dataset
        from thread_classifier import audit_threads
        from thread_corpus import load_honka_corpus

        # 1. Volume boundaries match Nichibunken-driven thread_corpus
        poems = load_honka_corpus(
            nijl_path=NIJL_PATH,
            overrides_path=OVERRIDES_PATH,
            nb_cache_path=NB_CACHE_PATH,
        )
        live_corr = {
            p.number: (p.volume, p.category) for p in poems if p.volume_corrected
        }
        static_corr = {
            num: (c.volume, c.category)
            for num, c in load_volume_boundaries(VOLUME_BOUNDARIES_PATH).items()
        }
        self.assertEqual(static_corr, live_corr)

        # 2. Threads match audit_threads Category 1
        audit_res = audit_threads(
            poems=poems,
            nijl_path=NIJL_PATH,
            overrides_path=OVERRIDES_PATH,
            nb_cache_path=NB_CACHE_PATH,
        )
        live_threads = [
            (t.thread_id, tuple(p.number for p in t.poems))
            for t in audit_res.cat1_threads
        ]
        static_threads = [
            (t.thread_id, t.poems) for t in load_threads_config(THREADS_PATH)
        ]
        self.assertEqual(static_threads, live_threads)

        # 3. All 114 waka odoriji expansions match Nichibunken-verified primary clauses
        honka, bekkan = load_nijl_records(NIJL_PATH)
        nb_ds = load_nichibunken_dataset(cache_path=NB_CACHE_PATH, allow_fetch=False)
        align = verify_alignment(honka, nb_ds, bekkan)
        od = crosscheck_odoriji(honka, align.aligned_map)

        clean_res = build_clean_records(
            raw_records=load_raw_nijl_records(NIJL_PATH),
            overrides=load_cleansing_overrides(OVERRIDES_PATH),
            volume_boundaries=load_volume_boundaries(VOLUME_BOUNDARIES_PATH),
            threads=load_threads_config(THREADS_PATH),
            strict_full_dataset=True,
        )
        clean_by_num = {r.number: r for r in clean_res.records}
        for row in od.rows:
            got_clause = clean_by_num[row.nijl_number].waka_display.split()[
                row.clause_index - 1
            ]
            self.assertEqual(
                got_clause,
                row.expanded_clause_primary,
                f"Waka odoriji mismatch on #{row.nijl_number} clause {row.clause_index}",
            )


if __name__ == "__main__":
    unittest.main()
