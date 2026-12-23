#!/usr/bin/env python3
"""Unit tests for Nichibunken HTML parser and Gyokuyoshu crosscheck logic."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import crosscheck_nichibunken as cc  # noqa: E402
import nichibunken_parser as nbp  # noqa: E402


SAMPLE_HTML_TEMPLATE = """<HTML>
<head>
<META http-equiv="Content-Type" content="text/html; charset={charset}">
<title>和歌データベース</title>
</head>
<body>
<a name="i016-001"></a>
<h2>
<b>玉葉集　巻一：春上</b>
</h2>
<table width="650" border="2">
<tr>
<td>00001</td><td>
<div align="left"><a name="i016-001-001"></a></div>
<div align="right">貫之　(035)<br><br></div>
<div align="left">けふにあけて−きのふににぬは−みなひとの−こころにはるの−たちにけらしも<br><br></div>
<div align="right">異同資料句番号：00001</div>
</td>
</tr>
</table>
<table width="650" border="2">
<tr>
<td>00002</td><td>
<div align="left"><a name="i016-001-002"></a></div>
<div align="right">番号外作者　(999)<br><br></div>
<div align="left">はなもまた−にほはぬころの−あさなあさな−なけやうくひす−はるとおもはむ<br><br></div>
<div align="right">異同資料句番号：00002</div>
</td>
</tr>
</table>
<a name="i016-002"></a>
<h2>
<b>玉葉集　巻二：春下</b>
</h2>
<table width="650" border="2">
<tr>
<td>00003</td><td>
<div align="left"><a name="i016-002-001"></a></div>
<div align="right">読人不知　(000)<br><br></div>
<div align="left">いかにまた−またせまたせて−さくらはな−みるほともなく−ちらむとすらむ<br><br></div>
<div align="right">異同資料句番号：00004</div>
</td>
</tr>
</table>
<a name="i016-021"></a>
<h2>
<b>玉葉集　異本歌</b>
</h2>
<table width="650" border="2">
<tr>
<td>02801</td><td>
<div align="left"><a name="i016-021-001"></a></div>
<div align="right">後鳥羽院　(099)<br><br></div>
<div align="left">きよみかた−ふしのけふりや−きえぬらむ−つきかけみかく−みほのうらなみ<br><br></div>
<div align="right">異同資料句番号：00003</div>
</td>
</tr>
</table>
</body>
</HTML>
"""


def _make_nb_entry(
    number: int,
    author_name: str,
    author_code: str,
    waka_kana: str,
    *,
    alt_number: int | None = None,
    section_id: str = "i016-001",
    section_title: str = "玉葉集　巻一：春上",
) -> nbp.NichibunkenEntry:
    clauses = tuple(waka_kana.split("\u2212"))
    return nbp.NichibunkenEntry(
        number=number,
        number_raw=f"{number:05d}",
        section_id=section_id,
        section_title=section_title,
        anchor_id=f"{section_id}-{number:03d}",
        author_raw=f"{author_name} ({author_code})",
        author_name=author_name,
        author_code=author_code,
        waka_kana=waka_kana,
        waka_clauses=clauses,
        alt_number=alt_number if alt_number is not None else number,
        alt_number_raw=(
            f"{alt_number:05d}" if alt_number is not None else f"{number:05d}"
        ),
    )


class TestNichibunkenParser(unittest.TestCase):
    """Tests for encoding detection, cache reuse, and HTML parsing."""

    def test_detect_and_decode_utf8_eucjp_cp932(self) -> None:
        for meta_name, py_enc in (
            ("UTF-8", "utf-8"),
            ("EUC-JP", "euc-jp"),
            ("Shift_JIS", "cp932"),
        ):
            # Replace U+2212 with ASCII hyphen only for encodings lacking U+2212 if needed;
            # euc-jp / cp932 lack U+2212 so replace with fullwidth minus in this encoding test
            sample = SAMPLE_HTML_TEMPLATE.format(charset=meta_name)
            if py_enc != "utf-8":
                sample = sample.replace("\u2212", "-")
            raw = sample.encode(py_enc)
            decoded, chosen, meta = nbp.detect_and_decode_html(raw)
            self.assertEqual(meta, meta_name)
            self.assertIn("玉葉集", decoded)
            self.assertIn("貫之", decoded)
            self.assertTrue(chosen in (py_enc, "shift_jis", "cp932", "euc_jp", "utf-8"))

    def test_detect_and_decode_empty_raises(self) -> None:
        with self.assertRaises(nbp.NichibunkenParseError):
            nbp.detect_and_decode_html(b"")

    def test_fetch_skips_network_when_cache_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "nichibunken.html"
            cache_file.write_bytes(b"<html>cached</html>")
            with mock.patch("urllib.request.urlopen") as mock_open:
                path, downloaded = nbp.fetch_nichibunken_html(
                    url="https://example.invalid/waka.html",
                    cache_path=cache_file,
                )
            self.assertEqual(path, cache_file)
            self.assertFalse(downloaded)
            mock_open.assert_not_called()

    def test_parse_and_summarize_entries(self) -> None:
        html = SAMPLE_HTML_TEMPLATE.format(charset="UTF-8")
        entries = nbp.parse_nichibunken_html(html)
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[0].number, 1)
        self.assertEqual(entries[0].author_name, "貫之")
        self.assertEqual(entries[0].author_code, "035")
        self.assertEqual(entries[0].alt_number, 1)
        self.assertEqual(len(entries[0].waka_clauses), 5)
        self.assertEqual(entries[0].section_title, "玉葉集　巻一：春上")
        self.assertEqual(entries[3].number, 2801)
        self.assertEqual(entries[3].alt_number, 3)

        summary = nbp.summarize_entries(
            entries=entries,
            encoding="utf-8",
            meta_charset="UTF-8",
            byte_size=len(html.encode("utf-8")),
        )
        self.assertEqual(summary.total_entries, 4)
        self.assertEqual(summary.min_number, 1)
        self.assertEqual(summary.max_number, 2801)
        self.assertEqual(summary.duplicate_numbers, ())
        self.assertEqual(len(summary.missing_numbers), 2797)
        self.assertEqual(summary.author_code_999_count, 1)
        self.assertEqual(summary.author_code_000_count, 1)
        self.assertEqual(len(summary.section_ranges), 3)

    def test_parse_author_field_malformed_raises(self) -> None:
        with self.assertRaises(nbp.NichibunkenParseError):
            nbp.parse_author_field("貫之 コードなし")

    def test_parse_empty_html_raises(self) -> None:
        with self.assertRaises(nbp.NichibunkenParseError):
            nbp.parse_nichibunken_html("<html><body>no poems</body></html>")


class TestOdorijiResolution(unittest.TestCase):
    """Tests for `＋＋` odoriji resolution across kana, 3-char traps, and kanji."""

    def test_pure_kana_2char(self) -> None:
        ok, uk, un, ml, ep, _, kanji, diff, _ = cc.resolve_single_odoriji_clause(
            "むら＋＋みえし", "むらむらみえし"
        )
        self.assertTrue(ok)
        self.assertEqual(uk, "むら")
        self.assertEqual(un, "むら")
        self.assertEqual(ml, 2)
        self.assertEqual(ep, "むらむらみえし")
        self.assertFalse(kanji)
        self.assertFalse(diff)

    def test_pure_kana_3char_traps(self) -> None:
        cases = [
            ("あさな＋＋", "あさなあさな", "あさな", "あさなあさな", False),
            ("またせ＋＋て", "またせまたせて", "またせ", "またせまたせて", False),
            ("ひとり＋＋か", "ひとりひとりか", "ひとり", "ひとりひとりか", False),
            ("あはれ＋＋と", "あはれあはれと", "あはれ", "あはれあはれと", False),
            ("おしみ＋＋て", "をしみをしみて", "おしみ", "おしみおしみて", True),
        ]
        for nc, bc, exp_unit, exp_clause, exp_diff in cases:
            with self.subTest(nc=nc):
                ok, _, un, ml, ep, _, kanji, diff, _ = (
                    cc.resolve_single_odoriji_clause(nc, bc)
                )
                self.assertTrue(ok)
                self.assertEqual(un, exp_unit)
                self.assertEqual(ml, 3)
                self.assertEqual(ep, exp_clause)
                self.assertFalse(kanji)
                self.assertEqual(diff, exp_diff)

    def test_kanji_single_char_and_kanji_kana_repeats(self) -> None:
        cases = [
            ("中＋＋に", "なかなかに", "なか", "中", 2, "中々に"),
            ("中＋＋なれは", "なかなかなれは", "なか", "中", 2, "中々なれは"),
            ("絶＋＋に", "たえたえに", "たえ", "絶", 2, "絶々に"),
            ("まつ色＋＋の", "まついろいろの", "いろ", "色", 2, "まつ色々の"),
            ("朝な＋＋なく", "あさなあさななく", "あさな", "朝な", 3, "朝な朝ななく"),
            ("絶ま＋＋に", "たえまたえまに", "たえま", "絶ま", 3, "絶ま絶まに"),
            ("今や＋＋と", "いまやいまやと", "いまや", "今や", 3, "今や今やと"),
        ]
        for nc, bc, uk, un, ml, ep in cases:
            with self.subTest(nc=nc):
                ok, got_uk, got_un, got_ml, got_ep, _, kanji, _, _ = (
                    cc.resolve_single_odoriji_clause(nc, bc)
                )
                self.assertTrue(ok)
                self.assertEqual(got_uk, uk)
                self.assertEqual(got_un, un)
                self.assertEqual(got_ml, ml)
                self.assertEqual(got_ep, ep)
                self.assertTrue(kanji)

    def test_kanji_prefix_pure_kana_repeat(self) -> None:
        ok, uk, un, ml, ep, _, kanji, diff, _ = cc.resolve_single_odoriji_clause(
            "鳥のこゑ＋＋", "とりのこゑこゑ"
        )
        self.assertTrue(ok)
        self.assertEqual(uk, "こゑ")
        self.assertEqual(un, "こゑ")
        self.assertEqual(ml, 2)
        self.assertEqual(ep, "鳥のこゑこゑ")
        self.assertFalse(kanji)
        self.assertFalse(diff)

        ok_post, uk_p, un_p, ml_p, ep_p, _, kanji_p, diff_p, _ = (
            cc.resolve_single_odoriji_clause("たえ＋＋見えて", "たえたえみえて")
        )
        self.assertTrue(ok_post)
        self.assertEqual(uk_p, "たえ")
        self.assertEqual(un_p, "たえ")
        self.assertEqual(ml_p, 2)
        self.assertEqual(ep_p, "たえたえ見えて")
        self.assertFalse(kanji_p)
        self.assertFalse(diff_p)

    def test_ambiguous_suffix_and_historical_kana_in_post(self) -> None:
        ok1, uk1, _, _, ep1, _, _, _, _ = cc.resolve_single_odoriji_clause(
            "はて＋＋は", "はてはては"
        )
        self.assertTrue(ok1)
        self.assertEqual(uk1, "はて")
        self.assertEqual(ep1, "はてはては")

        ok2, uk2, _, _, ep2, _, _, diff2, _ = cc.resolve_single_odoriji_clause(
            "とき＋＋よはき", "ときときよわき"
        )
        self.assertTrue(ok2)
        self.assertEqual(uk2, "とき")
        self.assertEqual(ep2, "ときときよはき")
        self.assertTrue(diff2)

    def test_unresolvable_clause(self) -> None:
        ok, *_ = cc.resolve_single_odoriji_clause("むら＋＋みえし", "まったくちかふうた")
        self.assertFalse(ok)


class TestAlignmentEmptyAuthorAndMissingChar(unittest.TestCase):
    """Tests for alignment shift detection, empty-author classification, and `■` check."""

    def test_alignment_detects_shift_and_aligns_via_alt_number(self) -> None:
        honka = [
            {
                "number": 1,
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "紀貫之",
                "kotobagaki": "",
                "waka_raw": "今日にあけて／昨日ににぬは／みな人の／心に春の／立にけらしな",
                "waka_display": "今日にあけて 昨日ににぬは みな人の 心に春の 立にけらしな",
                "notes": None,
            },
            {
                "number": 2,
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "後鳥羽院御製",
                "kotobagaki": "",
                "waka_raw": "清見かた／ふしの煙や／消ぬらん／月影みかく／みほの浦波",
                "waka_display": "清見かた ふしの煙や 消ぬらん 月影みかく みほの浦波",
                "notes": None,
            },
            {
                "number": 3,
                "volume": "玉葉和歌集巻第二",
                "category": "春歌下",
                "author": "西行法師",
                "kotobagaki": "",
                "waka_raw": "月すめは／谷にそ雲は／しつむめる／嶺ふきはらふ／風にしかれて",
                "waka_display": "月すめは 谷にそ雲は しつむめる 嶺ふきはらふ 風にしかれて",
                "notes": None,
            },
        ]
        entries = (
            _make_nb_entry(
                1,
                "貫之",
                "035",
                "けふにあけて−きのふににぬは−みなひとの−こころにはるの−たちにけらしも",
                alt_number=1,
                section_id="i016-001",
                section_title="玉葉集　巻一：春上",
            ),
            _make_nb_entry(
                2,
                "西行",
                "086",
                "つきすめは−たににそくもは−しつむめる−みねふきはらふ−かせにしかれて",
                alt_number=3,
                section_id="i016-001",
                section_title="玉葉集　巻一：春上",
            ),
            _make_nb_entry(
                2801,
                "後鳥羽院",
                "099",
                "きよみかた−ふしのけふりや−きえぬらむ−つきかけみかく−みほのうらなみ",
                alt_number=2,
                section_id="i016-021",
                section_title="玉葉集　異本歌",
            ),
        )
        summary = nbp.summarize_entries(entries, "utf-8", "UTF-8", 100)
        ds = nbp.NichibunkenDataset(
            source_path=Path("dummy.html"),
            entries=entries,
            summary=summary,
            by_number={e.number: e for e in entries},
            by_alt_number={e.alt_number: e for e in entries if e.alt_number},
        )

        al = cc.verify_alignment(honka=honka, nb_dataset=ds)
        self.assertEqual(al.aligned_count, 3)
        self.assertEqual(al.naive_same_number_matches, 1)
        self.assertEqual(al.naive_same_number_mismatches, 2)
        self.assertEqual(al.aligned_map[2].number, 2801)
        self.assertEqual(al.aligned_map[3].number, 2)
        # NIJL #3 is 春歌下, NB #2 is 巻一：春上 -> volume boundary mismatch flagged
        self.assertGreaterEqual(al.volume_boundary_mismatch_count, 1)

    def test_empty_author_classification_abc_and_consecutive(self) -> None:
        honka = [
            {
                "number": 10,
                "category": "恋歌一",
                "author": "和泉式部",
                "kotobagaki": "題しらす",
                "waka_display": "うた10",
                "notes": None,
            },
            {
                "number": 11,
                "category": "恋歌一",
                "author": "",
                "kotobagaki": "",
                "waka_display": "うた11",
                "notes": None,
            },
            {
                "number": 12,
                "category": "恋歌一",
                "author": "",
                "kotobagaki": "",
                "waka_display": "うた12",
                "notes": None,
            },
            {
                "number": 13,
                "category": "恋歌一",
                "author": "",
                "kotobagaki": "",
                "waka_display": "うた13",
                "notes": {"左注原表記": "この歌は夢に見えけるとなむ"},
            },
            {
                "number": 14,
                "category": "恋歌一",
                "author": "院御製",
                "kotobagaki": "",
                "waka_display": "うた14",
                "notes": None,
            },
            {
                "number": 15,
                "category": "恋歌一",
                "author": "",
                "kotobagaki": "",
                "waka_display": "うた15",
                "notes": None,
            },
            {
                "number": 16,
                "category": "恋歌一",
                "author": "西行法師",
                "kotobagaki": "",
                "waka_display": "うた16",
                "notes": None,
            },
            {
                "number": 17,
                "category": "恋歌一",
                "author": "",
                "kotobagaki": "",
                "waka_display": "うた17",
                "notes": None,
            },
        ]
        aligned = {
            10: _make_nb_entry(10, "和泉式部", "056", "うた"),
            11: _make_nb_entry(11, "和泉式部", "056", "うた"),  # Class A
            12: _make_nb_entry(12, "和泉式部", "056", "うた"),  # Class A (consecutive)
            13: _make_nb_entry(13, "番号外作者", "999", "うた"),  # Excluded (has notes)
            14: _make_nb_entry(14, "伏見院", "629", "うた"),
            15: _make_nb_entry(15, "番号外作者", "999", "うた"),  # Class C (high alert)
            16: _make_nb_entry(16, "西行", "086", "うた"),
            17: _make_nb_entry(17, "定家", "097", "うた"),  # Class B (distinct author)
        }

        res = cc.crosscheck_empty_authors(honka=honka, aligned_map=aligned)
        self.assertEqual(res.total_empty_author, 5)
        self.assertEqual(res.excluded_with_notes, 1)
        self.assertEqual(res.target_count, 4)
        self.assertEqual([r.nijl_number for r in res.class_a_rows], [11, 12])
        self.assertTrue(res.class_a_rows[1].is_consecutive_empty)
        self.assertEqual(res.class_a_rows[1].nearest_non_empty_author, "和泉式部")
        self.assertEqual([r.nijl_number for r in res.class_b_rows], [17])
        self.assertEqual([r.nijl_number for r in res.class_c_rows], [15])
        self.assertEqual([r.nijl_number for r in res.class_c_high_alert_rows], [15])

    def test_missing_char_secondary_check_and_report_render(self) -> None:
        honka = [
            {
                "number": 150,
                "volume": "玉葉和歌集巻第二",
                "category": "春歌下",
                "author": "尚侍藤原■子朝臣",
                "kotobagaki": "",
                "waka_raw": "はな＋＋／さきにけり／はるのやま／かすみたなひく／あけほののそら",
                "waka_display": "はな＋＋ さきにけり はるのやま かすみたなひく あけほののそら",
                "notes": None,
            },
            {
                "number": 730,
                "volume": "玉葉和歌集巻第五",
                "category": "秋歌下",
                "author": "土御門院御製",
                "kotobagaki": "晴後青山臨■近",
                "waka_raw": "あきかせの／ふきくるかたは／やまのはに／くももかからぬ／ゆふくれのそら",
                "waka_display": "あきかせの ふきくるかたは やまのはに くももかからぬ ゆふくれのそら",
                "notes": None,
            },
        ]
        entries = (
            _make_nb_entry(
                150,
                "番号外作者",
                "999",
                "はなはな−さきにけり−はるのやま−かすみたなひく−あけほののそら",
                alt_number=150,
                section_id="i016-002",
                section_title="玉葉集　巻二：春下",
            ),
            _make_nb_entry(
                729,
                "土御門院",
                "595",
                "あきかせの−ふきくるかたは−やまのはに−くももかからぬ−ゆふくれのそら",
                alt_number=730,
                section_id="i016-005",
                section_title="玉葉集　巻五：秋下",
            ),
        )
        summary = nbp.summarize_entries(entries, "utf-8", "UTF-8", 200)
        ds = nbp.NichibunkenDataset(
            source_path=Path("dummy.html"),
            entries=entries,
            summary=summary,
            by_number={e.number: e for e in entries},
            by_alt_number={e.alt_number: e for e in entries if e.alt_number},
        )
        al = cc.verify_alignment(honka=honka, nb_dataset=ds)
        od = cc.crosscheck_odoriji(honka=honka, aligned_map=al.aligned_map)
        ea = cc.crosscheck_empty_authors(honka=honka, aligned_map=al.aligned_map)
        mc = cc.crosscheck_missing_chars(honka=honka, aligned_map=al.aligned_map)

        self.assertEqual(len(mc), 2)
        self.assertTrue(mc[0].has_missing_char_in_author)
        self.assertEqual(mc[0].nb_author_code, "999")
        self.assertFalse(mc[1].has_missing_char_in_author)
        self.assertEqual(mc[1].nb_author_code, "595")

        report = cc.render_markdown_report(
            cc.CrosscheckReportData(
                nijl_path=Path("data/gyokuyoshu.json"),
                nb_dataset=ds,
                alignment=al,
                odoriji=od,
                empty_authors=ea,
                missing_chars=mc,
            )
        )
        for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5."):
            self.assertIn(heading, report)
        self.assertIn("尚侍藤原■子朝臣", report)


if __name__ == "__main__":
    unittest.main()
