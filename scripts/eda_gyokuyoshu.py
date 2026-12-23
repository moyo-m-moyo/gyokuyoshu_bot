#!/usr/bin/env python3
"""Exploratory Data Analysis (EDA) script for Gyokuyoshu (玉葉和歌集).

Reads `data/gyokuyoshu.json` in read-only mode and generates a comprehensive
Markdown EDA report covering four analytical axes to inform Bluesky Bot
requirements and tagging design:

1. Basic statistics & Bluesky 300-character posting constraint analysis
2. Calendar, solar-term, and annual event occurrences (including spelling variants)
3. Time-of-day signal occurrences & cross-tabulation across macro-categories
4. Seasonal volume number ranges & 5-quantile progression samples

Constraints:
- Standard library only (Python 3.10+).
- Does not modify input data files.
- Does not define final tag enums or output classified datasets.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Callable, Iterable, Sequence


EXCLUDED_CATEGORIES: tuple[str, ...] = (
    "（再掲）",
    "（異本歌）",
    "（別巻再掲）",
)

SEASONAL_CATEGORIES: tuple[str, ...] = (
    "春歌上",
    "春歌下",
    "夏歌",
    "秋歌上",
    "秋歌下",
    "冬歌",
)

LOVE_CATEGORIES: tuple[str, ...] = (
    "恋歌一",
    "恋歌二",
    "恋歌三",
    "恋歌四",
    "恋歌五",
)

VOLUME_ORDER_CATEGORIES: tuple[str, ...] = (
    "春歌上",
    "春歌下",
    "夏歌",
    "秋歌上",
    "秋歌下",
    "冬歌",
    "賀歌",
    "旅歌",
    "恋歌一",
    "恋歌二",
    "恋歌三",
    "恋歌四",
    "恋歌五",
    "雑歌一",
    "雑歌二",
    "雑歌三",
    "雑歌四",
    "雑歌五",
    "釈教歌",
    "神祇歌",
)

MACRO_CATEGORIES: tuple[str, ...] = ("四季部", "恋歌", "雑歌・その他")

REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "number",
        "number_raw",
        "volume",
        "category",
        "author",
        "kotobagaki",
        "waka_raw",
        "waka_display",
        "notes",
        "source_url",
    }
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Poem:
    """Normalized representation of a single Gyokuyoshu record."""

    id: str
    number: int | None
    number_raw: str
    volume: str
    category: str
    author: str
    kotobagaki: str
    waka_raw: str
    waka_display: str
    notes: dict[str, list[str]] | None
    source_url: str

    @property
    def is_excluded(self) -> bool:
        return self.category in EXCLUDED_CATEGORIES

    @property
    def macro_category(self) -> str:
        if self.category in SEASONAL_CATEGORIES:
            return "四季部"
        if self.category in LOVE_CATEGORIES:
            return "恋歌"
        return "雑歌・その他"

    def format_post_text(self) -> str:
        """Format poem using the tentative Bluesky post template.

        Template:
            {kotobagaki}\n{waka_display}\n— {author}（玉葉和歌集・{category}・{number}）
        If kotobagaki is empty, omit the first line.
        """
        num_str = str(self.number) if self.number is not None else self.number_raw
        footer = f"— {self.author}（玉葉和歌集・{self.category}・{num_str}）"
        if self.kotobagaki:
            return f"{self.kotobagaki}\n{self.waka_display}\n{footer}"
        return f"{self.waka_display}\n{footer}"


@dataclass(frozen=True)
class LengthDistribution:
    count: int
    min_len: int
    p25: float
    median: float
    p75: float
    p90: float
    p95: float
    max_len: int
    mean: float
    over_250: int
    over_300: int


@dataclass(frozen=True)
class LongestPoemSample:
    poem: Poem
    post_text: str
    total_len: int
    kotobagaki_len: int
    waka_len: int


@dataclass(frozen=True)
class BasicStatsResult:
    total_count: int
    honka_count: int
    excluded_total: int
    excluded_breakdown: dict[str, int]
    category_counts: list[tuple[str, int, str]]  # (category, count, volume)
    honka_number_min: int
    honka_number_max: int
    honka_missing_numbers: list[int]
    honka_duplicate_numbers: list[int]
    empty_kotobagaki_count: int
    empty_author_count: int
    waka_with_variant_note_count: int
    waka_with_odoriji_plus_count: int
    kotobagaki_with_missing_glyph_count: int
    notes_count: int
    notes_key_counts: dict[str, int]
    notes_samples: list[Poem]
    length_all: LengthDistribution
    length_with_kotobagaki: LengthDistribution
    length_without_kotobagaki: LengthDistribution
    length_histogram: list[tuple[str, int]]
    longest_samples: list[LongestPoemSample]


@dataclass(frozen=True)
class TermRule:
    """Pattern specification for calendar/event or time-of-day matching."""

    label: str
    group: str
    pattern: re.Pattern[str]
    pattern_desc: str
    note: str = ""
    preprocessor: Callable[[str], str] | None = None


@dataclass(frozen=True)
class CalendarTermStat:
    label: str
    group: str
    pattern_desc: str
    note: str
    total_hits: int
    kotobagaki_hits: int
    waka_hits: int
    category_breakdown: list[tuple[str, int]]
    matched_forms: list[tuple[str, int]]


@dataclass(frozen=True)
class KotobagakiTopicStat:
    category_group: str
    keyword: str
    count: int
    sample_kotobagaki: str


@dataclass(frozen=True)
class CalendarAnalysisResult:
    non_empty_kotobagaki_count: int
    unique_kotobagaki_count: int
    top_kotobagaki: list[tuple[str, int]]
    term_stats: list[CalendarTermStat]
    extra_kotobagaki_topics: list[KotobagakiTopicStat]
    extracted_dai_top: list[tuple[str, int]]


@dataclass(frozen=True)
class TimeSignalStat:
    label: str
    group: str
    pattern_desc: str
    note: str
    total_hits: int
    kotobagaki_hits: int
    waka_hits: int
    macro_counts: dict[str, int]
    matched_forms: list[tuple[str, int]]


@dataclass(frozen=True)
class TimeOfDayAnalysisResult:
    macro_totals: dict[str, int]
    signal_stats: list[TimeSignalStat]
    any_hit_count: int
    no_hit_count: int
    no_hit_by_macro: dict[str, int]
    direct_only_any_hit_count: int
    direct_only_no_hit_count: int
    direct_only_no_hit_by_macro: dict[str, int]
    raw_moon_total: int
    calendar_only_moon_total: int
    raw_asa_with_asomi_total: int
    raw_kure_seasonal_total: int


@dataclass(frozen=True)
class QuantileSample:
    position_label: str
    index_in_category: int
    poem: Poem


@dataclass(frozen=True)
class SeasonSummary:
    category: str
    volume: str
    count: int
    start_number: int
    end_number: int
    is_contiguous: bool
    quantile_ranges: list[tuple[str, int, int, int]]  # (label, start_num, end_num, count)
    boundary_samples: list[QuantileSample]


@dataclass(frozen=True)
class BoundaryAnomaly:
    poem: Poem
    expected_context: str
    next_poem: Poem | None


@dataclass(frozen=True)
class SeasonProgressionResult:
    seasons: list[SeasonSummary]
    boundary_anomalies: list[BoundaryAnomaly]


# ---------------------------------------------------------------------------
# Loading & validation
# ---------------------------------------------------------------------------


def load_poems(json_path: Path) -> list[Poem]:
    """Load and validate Gyokuyoshu JSON records in read-only mode."""
    if not json_path.exists():
        raise FileNotFoundError(f"Input JSON file not found: {json_path}")
    if not json_path.is_file():
        raise ValueError(f"Input path is not a file: {json_path}")

    try:
        raw_text = json_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Failed to read {json_path}: {exc}") from exc

    try:
        raw_data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {json_path}: {exc}") from exc

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected top-level JSON array, got {type(raw_data).__name__}")

    poems: list[Poem] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise ValueError(f"Record #{idx} is not a JSON object")
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(f"Record #{idx} missing required keys: {sorted(missing)}")

        notes_val = item["notes"]
        if notes_val is not None and not isinstance(notes_val, dict):
            raise ValueError(f"Record #{idx} has invalid notes type: {type(notes_val).__name__}")

        poems.append(
            Poem(
                id=str(item["id"]),
                number=int(item["number"]) if item["number"] is not None else None,
                number_raw=str(item["number_raw"]),
                volume=str(item["volume"]),
                category=str(item["category"]),
                author=str(item["author"]),
                kotobagaki=str(item["kotobagaki"]),
                waka_raw=str(item["waka_raw"]),
                waka_display=str(item["waka_display"]),
                notes=notes_val,
                source_url=str(item["source_url"]),
            )
        )
    return poems


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def percentile(sorted_values: Sequence[int], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) from sorted integers."""
    if not sorted_values:
        return 0.0
    if pct <= 0.0:
        return float(sorted_values[0])
    if pct >= 100.0:
        return float(sorted_values[-1])
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_values[int(k)])
    return sorted_values[f] * (c - k) + sorted_values[c] * (k - f)


def summarize_lengths(lengths: Sequence[int]) -> LengthDistribution:
    if not lengths:
        return LengthDistribution(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0)
    s = sorted(lengths)
    return LengthDistribution(
        count=len(s),
        min_len=s[0],
        p25=percentile(s, 25.0),
        median=float(statistics.median(s)),
        p75=percentile(s, 75.0),
        p90=percentile(s, 90.0),
        p95=percentile(s, 95.0),
        max_len=s[-1],
        mean=float(statistics.mean(s)),
        over_250=sum(1 for x in s if x > 250),
        over_300=sum(1 for x in s if x > 300),
    )


def pct_str(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00%"
    return f"{(numerator / denominator) * 100.0:.2f}%"


def escape_md_cell(text: str) -> str:
    """Escape pipe characters and normalize newlines for Markdown table cells."""
    return text.replace("|", "\\|").replace("\n", "<br>")


# ---------------------------------------------------------------------------
# Axis 1: Basic stats & Bluesky 300-char constraint
# ---------------------------------------------------------------------------


def analyze_basic_stats(poems: Sequence[Poem]) -> BasicStatsResult:
    honka = [p for p in poems if not p.is_excluded]
    excluded = [p for p in poems if p.is_excluded]

    excl_counter = Counter(p.category for p in excluded)
    excluded_breakdown = {cat: excl_counter.get(cat, 0) for cat in EXCLUDED_CATEGORIES}

    cat_counter = Counter(p.category for p in honka)
    cat_vol_map: dict[str, str] = {}
    for p in honka:
        cat_vol_map.setdefault(p.category, p.volume)

    ordered_cats: list[str] = [c for c in VOLUME_ORDER_CATEGORIES if c in cat_counter]
    for c in sorted(cat_counter):
        if c not in ordered_cats:
            ordered_cats.append(c)
    category_counts = [(c, cat_counter[c], cat_vol_map.get(c, "")) for c in ordered_cats]

    nums = [p.number for p in honka if p.number is not None]
    min_num = min(nums) if nums else 0
    max_num = max(nums) if nums else 0
    num_counter = Counter(nums)
    duplicates = sorted(n for n, c in num_counter.items() if c > 1)
    missing = sorted(set(range(min_num, max_num + 1)) - set(nums)) if nums else []

    empty_kotobagaki = sum(1 for p in honka if not p.kotobagaki)
    empty_author = sum(1 for p in honka if not p.author)
    waka_variant_note = sum(1 for p in honka if "＊" in p.waka_display)
    waka_odoriji_plus = sum(1 for p in honka if "＋＋" in p.waka_display)
    kotobagaki_missing_glyph = sum(1 for p in honka if "■" in p.kotobagaki or "■" in p.waka_display)

    notes_poems = [p for p in honka if p.notes]
    notes_key_counter: Counter[str] = Counter()
    for p in notes_poems:
        if p.notes:
            for k in p.notes:
                notes_key_counter[k] += 1

    all_formatted: list[LongestPoemSample] = []
    lengths_all: list[int] = []
    lengths_with_k: list[int] = []
    lengths_without_k: list[int] = []

    for p in honka:
        text = p.format_post_text()
        tlen = len(text)
        lengths_all.append(tlen)
        if p.kotobagaki:
            lengths_with_k.append(tlen)
        else:
            lengths_without_k.append(tlen)
        all_formatted.append(
            LongestPoemSample(
                poem=p,
                post_text=text,
                total_len=tlen,
                kotobagaki_len=len(p.kotobagaki),
                waka_len=len(p.waka_display),
            )
        )

    bins: list[tuple[str, Callable[[int], bool]]] = [
        ("<= 60文字", lambda n: n <= 60),
        ("61〜80文字", lambda n: 61 <= n <= 80),
        ("81〜100文字", lambda n: 81 <= n <= 100),
        ("101〜150文字", lambda n: 101 <= n <= 150),
        ("151〜200文字", lambda n: 151 <= n <= 200),
        ("201〜250文字", lambda n: 201 <= n <= 250),
        ("251〜300文字", lambda n: 251 <= n <= 300),
        ("301文字以上", lambda n: n >= 301),
    ]
    histogram = [(label, sum(1 for x in lengths_all if pred(x))) for label, pred in bins]

    all_formatted.sort(key=lambda s: (-s.total_len, s.poem.number or 0))

    return BasicStatsResult(
        total_count=len(poems),
        honka_count=len(honka),
        excluded_total=len(excluded),
        excluded_breakdown=excluded_breakdown,
        category_counts=category_counts,
        honka_number_min=min_num,
        honka_number_max=max_num,
        honka_missing_numbers=missing,
        honka_duplicate_numbers=duplicates,
        empty_kotobagaki_count=empty_kotobagaki,
        empty_author_count=empty_author,
        waka_with_variant_note_count=waka_variant_note,
        waka_with_odoriji_plus_count=waka_odoriji_plus,
        kotobagaki_with_missing_glyph_count=kotobagaki_missing_glyph,
        notes_count=len(notes_poems),
        notes_key_counts=dict(notes_key_counter.most_common()),
        notes_samples=notes_poems[:10],
        length_all=summarize_lengths(lengths_all),
        length_with_kotobagaki=summarize_lengths(lengths_with_k),
        length_without_kotobagaki=summarize_lengths(lengths_without_k),
        length_histogram=histogram,
        longest_samples=all_formatted[:5],
    )


# ---------------------------------------------------------------------------
# Axis 2: Calendar, solar terms, and annual events
# ---------------------------------------------------------------------------


def build_calendar_rules() -> list[TermRule]:
    """Build precision regex rules for calendar, solar-term, and event expressions.

    Each rule captures historical kana orthography (歴史的仮名遣い・清濁無表記・踊り字)
    while guarding against common false positives (e.g., きく='聞く', むめ='沈むめる',
    近江更衣=court rank).
    """
    specs: list[tuple[str, str, str, str]] = [
        # --- 新春・春 ---
        (
            "元日・正月・む月",
            "春・新春",
            r"元日|元三|正月|む月|むつき|睦月|年のはしめ|としのはしめ|年の始",
            "元日宴・む月・むつき等の新年表現",
        ),
        (
            "立春・はるたつ",
            "春・節気",
            r"立春|はるたつ|春たつ|春立|はる立|春きぬ|はるきぬ|春くる|春来|心に春の\s*立",
            "立春・春立つ・春来ぬ等（#1「心に春の 立にけらしな」含む）",
        ),
        (
            "子日（ねの日）",
            "春・行事",
            r"子日|子の日|ねの日|ねのひ",
            "正月初子の日の小松引き",
        ),
        (
            "若菜（わかな）",
            "春・行事",
            r"若菜|わかな|わか菜|若な",
            "人日・七種に関連する若菜摘み",
        ),
        (
            "白馬・踏歌・節会",
            "春・宮中行事",
            r"白馬|あをうま|踏歌|節会|せちゑ",
            "※正月の白馬・踏歌は0件。ヒット1件(#1014)は十一月五節の午日節会",
        ),
        (
            "梅",
            "春・景物",
            r"梅",
            "※仮名「むめ」は「しつむめる」1件のみで偽陽性のため除外、漢字「梅」で捕捉",
        ),
        (
            "鶯（うくひす）",
            "春・景物",
            r"鶯|うくひす|うぐひす",
            "早春の代表景物",
        ),
        (
            "柳（やなき）",
            "春・景物",
            r"柳|やなき|やなぎ",
            "春歌上の主要景物",
        ),
        (
            "桜（さくら）",
            "春・景物",
            r"桜|櫻|さくら",
            "※「花」単独は広義のため別軸とし、明示的な桜表記のみ集計",
        ),
        (
            "三月尽・弥生尽・暮春",
            "春・月末/季末",
            r"三月尽|弥生尽|弥生のつこもり|三月つこもり|三月晦日|暮春|春のくれ|はるのくれ|春暮|暮行春|くれゆく春|ゆく春|行春",
            "春の終わり・弥生晦日",
        ),
        # --- 夏 ---
        (
            "更衣（ころもかへ）",
            "夏・行事",
            r"(?<!近江)更衣|ころもかへ|衣かへ|衣替|ころもかえ",
            "※官位「近江更衣」（#1360）を除外した季節行事の更衣",
        ),
        (
            "賀茂祭・葵（あふひ）",
            "夏・行事",
            r"賀茂祭|かも祭|葵|あふひ|あをひ|御禊",
            "四月の賀茂祭・葵",
        ),
        (
            "卯花・卯月",
            "夏・景物/暦月",
            r"卯花|卯の花|うのはな|うの花|卯月|う月",
            "初夏の景物・四月異称",
        ),
        (
            "郭公・時鳥（ほとゝきす）",
            "夏・景物",
            r"郭公|時鳥|杜鵑|子規|ほとゝきす|ほとときす|ほととぎす",
            "夏歌最多クラスの景物（漢字・踊り字揺れ大）",
        ),
        (
            "端午・あやめ・五月五日",
            "夏・行事",
            r"端午|五月五日|五月四日|あやめ|菖蒲|さうふ",
            "※恋歌・雑歌の掛詞「あやめ（文目）」含む実数",
        ),
        (
            "早苗・田植",
            "夏・農事",
            r"早苗|さなへ|さなえ|田植|たうゑ",
            "五月の農事",
        ),
        (
            "五月雨（さみたれ）",
            "夏・気象",
            r"五月雨|さみたれ|さみだれ",
            "梅雨期の代表語",
        ),
        (
            "蛍（ほたる）",
            "夏・景物",
            r"蛍|螢|ほたる",
            "仲夏〜晩夏の景物",
        ),
        (
            "納涼・夏祓・六月祓・みな月",
            "夏・行事/月末",
            r"納涼|夏はらへ|夏祓|六月祓|六月晦日|なこしのはらへ|みな月|水無月|みそき|みそぎ",
            "六月晦日の夏越の祓・納涼",
        ),
        # --- 秋 ---
        (
            "立秋・秋たつ・初秋",
            "秋・節気",
            r"立秋|秋たつ|あきたつ|秋立|あき立|秋きぬ|あききぬ|秋来|七月一日|早秋|初秋",
            "立秋・七月一日・初秋/早秋題",
        ),
        (
            "七夕（たなはた）・星合",
            "秋・行事",
            r"七夕|たなはた|たなばた|七月七日|星合|ほしあひ|乞巧|彦星|ひこほし|織女|あまの川|天の川|あまのかは|天川|天河",
            "七月七日の七夕・天の川・彦星関連",
        ),
        (
            "萩・荻（秋草）",
            "秋・景物",
            r"萩|秋はき|小はき|荻|をきの葉|をきのは",
            "※「はき」「をき」単独の動詞誤爆を避け、漢字および明示複合語のみ集計",
        ),
        (
            "初雁・雁（かり）",
            "秋・景物",
            r"初雁|はつかり|帰雁|かりかね|雁",
            "※「かり（仮/刈）」の誤爆を避け漢字・複合語で集計",
        ),
        (
            "鹿（さをしか）",
            "秋・景物",
            r"鹿|さをしか|さほしか|小男鹿|さ牡鹿",
            "※「しか（然/助動詞）」の誤爆を避け漢字・さをしか等で集計",
        ),
        (
            "十五夜・名月・望月・駒迎",
            "秋・行事",
            r"八月十五夜|十五夜|名月|明月|もち月|望月|駒迎|こまむかへ",
            "八月十五夜（中秋）および駒迎",
        ),
        (
            "十三夜（九月十三夜）",
            "秋・行事",
            r"九月十三夜|十三夜",
            "後の名月（九月十三夜）",
        ),
        (
            "重陽・菊",
            "秋・行事/景物",
            r"重陽|九月九日|菊|しらきく|白きく|きくの花|八重きく|山きく",
            "※仮名「きく」単独は動詞「聞く」・かきくもり等の偽陽性54件を除外",
        ),
        (
            "紅葉（もみち）",
            "秋・景物",
            r"紅葉|もみち|もみぢ|黄葉",
            "秋歌下〜冬歌初頭の主要景物",
        ),
        (
            "九月尽・九月晦日・暮秋",
            "秋・月末/季末",
            r"九月尽|九月晦日|九月つこもり|長月のつこもり|暮秋|秋のくれ|あきのくれ|秋暮|秋そ暮|秋は暮|行秋|ゆく秋|暮行秋",
            "九月晦日・暮秋",
        ),
        # --- 冬 ---
        (
            "神無月・立冬・初冬",
            "冬・暦月/節気",
            r"神無月|かみな月|かみなつき|立冬|初冬|十月つこもり|十月はかり|十月",
            "十月・神無月・初冬（詞書日付の「十月」含む）",
        ),
        (
            "時雨（しくれ）",
            "冬・気象",
            r"時雨|しくれ|しぐれ",
            "初冬を中心に秋末・雑歌にも分布",
        ),
        (
            "落葉・木枯・霜",
            "冬・景物",
            r"落葉|おちは|木枯|こからし|霜",
            "※仮名「しも」は強意助詞のため除外、漢字「霜」で集計",
        ),
        (
            "五節・神楽・臨時祭・霜月",
            "冬・宮中行事",
            r"五節|豊明|とよのあかり|新嘗|神楽|かくら|かぐら|臨時祭|霜月|しも月",
            "十一月の宮中・社寺祭事",
        ),
        (
            "千鳥・氷・雪",
            "冬・景物",
            r"千鳥|ちとり|ちどり|氷|こほり|雪",
            "※仮名「ゆき」は動詞「行き」との誤爆を避け漢字「雪」で集計",
        ),
        (
            "冬至",
            "冬・節気",
            r"冬至",
            "出現実数確認用（二十四節気）",
        ),
        (
            "仏名（ふつみやう）",
            "冬・宮中行事",
            r"仏名|佛名|ふつみやう",
            "十二月の御仏名会",
        ),
        (
            "歳暮・としのくれ・師走",
            "冬・年末",
            r"歳暮|としのくれ|年のくれ|年の暮|としの暮|年くれ|としくれ|年暮|暮行とし|暮行年|年のはて|としのはて|師走|しはす|十二月",
            "年末全般（歳暮・師走・年の暮）",
        ),
        (
            "除夜・師走晦日",
            "冬・年末行事",
            r"除夜|しはすのつこもり|十二月晦日|大晦日|おほつこもり|年のつこもり",
            "大晦日・除夜に限定した実数",
        ),
    ]
    return [
        TermRule(label=lbl, group=grp, pattern=re.compile(pat), pattern_desc=pat, note=note)
        for lbl, grp, pat, note in specs
    ]


def analyze_calendar(honka: Sequence[Poem]) -> CalendarAnalysisResult:
    non_empty_k = [p.kotobagaki for p in honka if p.kotobagaki]
    k_counter = Counter(non_empty_k)
    top_40 = k_counter.most_common(40)

    term_stats: list[CalendarTermStat] = []
    for rule in build_calendar_rules():
        total_hits = 0
        k_hits = 0
        w_hits = 0
        cat_counter: Counter[str] = Counter()
        form_counter: Counter[str] = Counter()

        for p in honka:
            k_matches = rule.pattern.findall(p.kotobagaki)
            w_matches = rule.pattern.findall(p.waka_display)
            if k_matches:
                k_hits += 1
            if w_matches:
                w_hits += 1
            if k_matches or w_matches:
                total_hits += 1
                cat_counter[p.category] += 1
                for m in k_matches + w_matches:
                    form_counter[m] += 1

        term_stats.append(
            CalendarTermStat(
                label=rule.label,
                group=rule.group,
                pattern_desc=rule.pattern_desc,
                note=rule.note,
                total_hits=total_hits,
                kotobagaki_hits=k_hits,
                waka_hits=w_hits,
                category_breakdown=cat_counter.most_common(),
                matched_forms=form_counter.most_common(12),
            )
        )

    # Additional frequent events / poetic occasions / dai in kotobagaki
    extra_probes: list[tuple[str, str, str, Callable[[str], str] | None]] = [
        ("歌会・定数歌", "百首（百首歌・百首御歌等）", r"百首", None),
        ("歌会・定数歌", "歌合（千五百番・六百番等）", r"歌合", None),
        ("歌会・定数歌", "十首（十首歌等）", r"(?<![二三四五六七八九])十首", None),
        ("歌会・定数歌", "五十首（五十首歌等）", r"五十首", None),
        ("歌会・定数歌", "三十首・卅首", r"三十首|卅首", None),
        ("歌会・定数歌", "三首・十五首・廿首", r"三首|十五首|廿首|二十首", None),
        ("宮中・公家行事", "屏風・障子（屏風歌等）", r"屏風|障子", None),
        ("宮中・公家行事", "算賀・慶賀・大嘗会（賀茂/志賀等除外）", r"(?<![伊志敦])賀(?!茂)|大嘗会", None),
        ("宮中・公家行事", "御幸・行幸", r"御幸|行幸", None),
        ("宮中・公家行事", "庚申（庚申歌合・御会）", r"庚申", None),
        ("社寺・法会", "社寺奉納・参詣（賀茂/春日/日吉/住吉/熊野/伊勢等）", r"賀茂|春日|日吉|住吉|熊野|伊勢|太神宮|石清水|八幡|清水寺|初瀬|高野", None),
        ("社寺・法会", "法会・経典（一品経・法華経・八講・供養等）", r"一品経|法華経|八講|供養|仏事|法文", None),
        ("頻出題名（四季）", "月（天体/題名としての月・暦月除外）", r"月", strip_calendar_months),
        ("頻出題名（四季）", "花（花歌・落花等）", r"花", None),
        ("頻出題名（四季）", "雪（雪歌等）", r"雪", None),
        ("頻出題名（四季）", "郭公・時鳥", r"郭公|時鳥", None),
        ("頻出題名（四季）", "露・霧", r"露|霧", None),
        ("頻出題名（四季）", "雁・帰雁", r"雁", None),
        ("頻出題名（四季）", "春雨・村雨・雨", r"春雨|村雨|雨", None),
        ("頻出題名（恋）", "恋題（忍恋/待恋/逢恋/不逢恋/恨恋/絶恋/久恋/寄〜恋）", r"(?:忍|初|待|逢|不逢|後朝|恨|絶|久|寄[^、\s]{1,3})恋", None),
        ("頻出題名（雑・釈教・神祇）", "旅・羈旅", r"旅", None),
        ("頻出題名（雑・釈教・神祇）", "述懐・懐旧", r"述懐|懐旧", None),
        ("頻出題名（雑・釈教・神祇）", "山家・田家・海辺・閑居", r"山家|田家|海辺|閑居", None),
        ("頻出題名（雑・釈教・神祇）", "神祇・釈教・祝（祝部姓除外）", r"神祇|釈教|祝(?!部)", None),
        ("頻出題名（雑・釈教・神祇）", "哀傷・崩御・身まかり", r"かくれさせ給|身まかり|をくれて|忌|哀傷|無常", None),
    ]
    extra_topics: list[KotobagakiTopicStat] = []
    for grp, kw_label, pat, prep in extra_probes:
        rx = re.compile(pat)
        matched_ks = [
            p.kotobagaki
            for p in honka
            if p.kotobagaki and rx.search(prep(p.kotobagaki) if prep else p.kotobagaki)
        ]
        sample = matched_ks[0] if matched_ks else ""
        if len(sample) > 48:
            sample = sample[:48] + "…"
        extra_topics.append(
            KotobagakiTopicStat(
                category_group=grp,
                keyword=kw_label,
                count=len(matched_ks),
                sample_kotobagaki=sample,
            )
        )

    # Extract explicit dai phrases ("Xの心を", "Xといふこと", "Xをよめる/よみ侍ける")
    dai_re = re.compile(
        r"([^、。，\s\nにをてよりへと（）]{2,14})(?:の心を|といふこと|といふ事|と云事|と云こと|をよめる|をよみ|を詠|をよませ)"
    )
    dai_counter: Counter[str] = Counter()
    for k in non_empty_k:
        for m in dai_re.finditer(k):
            dai = m.group(1)
            if dai not in {"いふ心", "おなし", "同し", "おなし心", "同し心"}:
                dai_counter[dai] += 1

    return CalendarAnalysisResult(
        non_empty_kotobagaki_count=len(non_empty_k),
        unique_kotobagaki_count=len(k_counter),
        top_kotobagaki=top_40,
        term_stats=term_stats,
        extra_kotobagaki_topics=extra_topics,
        extracted_dai_top=dai_counter.most_common(30),
    )


# ---------------------------------------------------------------------------
# Axis 3: Time-of-day signals & macro-category cross-tabulation
# ---------------------------------------------------------------------------

CALENDAR_MONTH_RE = re.compile(
    r"(?:(?:正|二|三|四|五|六|七|八|九|十|十一|十二|閏|む|さ|う|卯|みな|水無|神無|かみな|長|なか|霜|しも|葉|は|毎|年|幾|いく|ひと|一|ふた|み|よ|いつ)月)"
    r"|五月雨|月日|月次|月ころ|月比|月毎|月なみ|月並|月をへ|月のかす"
)

SEASONAL_KURE_RE = re.compile(
    r"歳暮|暮春|暮秋"
    r"|年の暮|としの暮|年のくれ|としのくれ|年くれ|としくれ|年暮"
    r"|春の暮|はるの暮|春のくれ|はるのくれ|春暮|春は暮|春そ暮|春をくれ|暮行春|くれゆく春"
    r"|秋の暮|あきの暮|秋のくれ|あきのくれ|秋暮|秋は暮|秋そ暮|秋をくれ|暮行秋|くれゆく秋"
    r"|暮行とし|暮行年|くれゆくとし|くれゆく年"
)


def strip_calendar_months(text: str) -> str:
    return CALENDAR_MONTH_RE.sub("", text)


def strip_seasonal_kure(text: str) -> str:
    return SEASONAL_KURE_RE.sub("", text)


def build_time_signal_rules() -> list[TermRule]:
    """Build precision regex rules for time-of-day signals.

    Direct time-of-day cues (13 items) + indirect nocturnal/sleep cues (4 items: 月・星・夢・枕).
    """
    return [
        TermRule(
            label="暁（あかつき）",
            group="直接・黎明",
            pattern=re.compile(r"暁|あかつき"),
            pattern_desc=r"暁|あかつき",
            note="夜明け前（未明〜暁）",
        ),
        TermRule(
            label="有明（ありあけ）",
            group="直接・黎明",
            pattern=re.compile(r"有明|ありあけ|有あけ|あり明"),
            pattern_desc=r"有明|ありあけ|有あけ|あり明",
            note="夜明けに残る月・黎明",
        ),
        TermRule(
            label="あけぼの（曙）",
            group="直接・黎明",
            pattern=re.compile(r"曙|あけほの|あけぼの|明ほの|明ぼの"),
            pattern_desc=r"曙|あけほの|あけぼの|明ほの|明ぼの",
            note="ほのぼのと明ける頃",
        ),
        TermRule(
            label="しののめ（東雲）",
            group="直接・黎明",
            pattern=re.compile(r"東雲|しのゝめ|しののめ"),
            pattern_desc=r"東雲|しのゝめ|しののめ",
            note="明け方の空",
        ),
        TermRule(
            label="朝（あさ・今朝）",
            group="直接・朝",
            pattern=re.compile(
                r"朝(?!臣|廷|鮮|倉|顔|かほ)|今朝|あさけ|あさゐる|あさな＋＋|あさ日|(?<![さや露さむつゆ])けさ(?![うせ])"
            ),
            pattern_desc=r"朝(?!臣|廷|鮮|倉|顔|かほ)|今朝|あさけ|あさゐる|あさな＋＋|あさ日|(?<![さや露さむつゆ])けさ(?![うせ])",
            note="「朝臣」・浅き/麻・さやけさ/露けさ/けさう（懸想）等の偽陽性を除外",
        ),
        TermRule(
            label="昼（ひる）",
            group="直接・昼",
            pattern=re.compile(r"昼|ひるつかた|ひるなから|ひるま"),
            pattern_desc=r"昼|ひるつかた|ひるなから|ひるま",
            note="「ひるま（干る間/昼間の掛詞）」含む全実例を捕捉",
        ),
        TermRule(
            label="夕（ゆふ）",
            group="直接・夕",
            pattern=re.compile(
                r"夕|ゆふくれ|ゆふへ|ゆふ霞|ゆふたち|ゆふ山|ゆふきり|ゆふこえ|ゆふけふり|ゆふなかめ|ゆふかせ|ゆふその"
            ),
            pattern_desc=r"夕|ゆふくれ|ゆふへ|ゆふ霞|ゆふたち|ゆふ山|ゆふきり|ゆふこえ|ゆふけふり|ゆふなかめ|ゆふかせ|ゆふその",
            note="「ゆふ（木綿・結ふ：ゆふたすき/しらゆふ/しめゆふ等）」を除外",
        ),
        TermRule(
            label="夕暮（ゆふくれ）",
            group="直接・夕",
            pattern=re.compile(r"夕暮|夕くれ|ゆふくれ|夕ぐれ|ゆふぐれ"),
            pattern_desc=r"夕暮|夕くれ|ゆふくれ|夕ぐれ|ゆふぐれ",
            note="「夕」および「暮」と一部重複（各語独立カウント）",
        ),
        TermRule(
            label="暮（日暮れ系）",
            group="直接・夕",
            pattern=re.compile(
                r"暮|夕くれ|ゆふくれ|日くれ|ひくれ|くれぬ|くれかゝ|くれかた|くれゆく|くれ行|くれなん|くれはて|くれそむ|くれこそ|くれす|すみくれ|ひゝきくれ|なくくれ"
            ),
            pattern_desc=r"(季節の暮れ除去後) 暮|夕くれ|ゆふくれ|日くれ|くれぬ|くれかゝ|くれかた|くれゆく|くれなん 等",
            note="歳暮・暮春・暮秋・年の暮・春の暮・秋の暮、および「かくれ/しくれ/春くれは/くれなゐ」を除外",
            preprocessor=strip_seasonal_kure,
        ),
        TermRule(
            label="宵（よひ・今宵）",
            group="直接・宵",
            pattern=re.compile(r"宵|今宵|こよひ|よひのま|よひ＋＋|よひあかつき|まつよひ|待よひ|いさよひ|契らぬよひ"),
            pattern_desc=r"宵|今宵|こよひ|よひのま|よひ＋＋|よひあかつき|まつよひ|待よひ|いさよひ|契らぬよひ",
            note="「かよひ（通ひ）・まよひ（迷ひ）・をよひ（及び）」を除外",
        ),
        TermRule(
            label="夜（よる・さ夜）",
            group="直接・夜",
            pattern=re.compile(
                r"夜|さよふけ|さよ更|さよの枕|さよ千鳥|よるの鶴|(?<=[のては、\s])よる(?=[こそとふ])"
            ),
            pattern_desc=r"夜|さよふけ|さよ更|さよの枕|さよ千鳥|よるの鶴|(?<=[のては、\s])よる(?=[こそとふ])",
            note="「かたよる/立よる/吹よる（寄る）」「程なさよ/いさよひ」等の偽陽性を除外",
        ),
        TermRule(
            label="夜半（よは・夜はの）",
            group="直接・夜",
            pattern=re.compile(r"夜半|夜はの|夜はかな|夜はゝ|夜はふかく|なるよは"),
            pattern_desc=r"夜半|夜はの|夜はかな|夜はゝ|夜はふかく|なるよは",
            note="旧仮名表記「夜はの〜」を含め、「よはる（弱る）/をよはぬ/よはひ（齢）」を除外",
        ),
        TermRule(
            label="深夜（夜更け・夜中）",
            group="直接・深夜",
            pattern=re.compile(
                r"深夜|夜中|よなか|丑|うしみつ|(?:さ夜|さよ|夜)(?:も|そ|や|の)?(?:更|ふけ|ふか)|(?:更|ふけ|ふくる)(?:ゆく|行|ぬる)?夜"
            ),
            pattern_desc=r"深夜|夜中|よなか|丑|うしみつ|(?:さ夜|さよ|夜)(?:も|そ|や|の)?(?:更|ふけ|ふか)|(?:更|ふけ|ふくる)(?:ゆく|行|ぬる)?夜",
            note="「深夜」漢字単独に加え「さ夜更て」「ふくる夜」「夜ふかき」等の夜更け表現を包含",
        ),
        TermRule(
            label="月（天体の月）",
            group="間接・夜間景物",
            pattern=re.compile(r"月"),
            pattern_desc=r"(暦月・月日・五月雨等除去後) 月",
            note="正月〜十二月・む月・さ月・神無月・五月雨・月日・年月等の暦月表記を除外（仮名「つき」は天体用例なし）",
            preprocessor=strip_calendar_months,
        ),
        TermRule(
            label="星（ほし）",
            group="間接・夜間景物",
            pattern=re.compile(r"星|ほしのくら|かくれぬほし|ほしとのみ|ほしとは|ほしきよき|ほしいつる|ほしの光"),
            pattern_desc=r"星|ほしのくら|かくれぬほし|ほしとのみ|ほしとは|ほしきよき|ほしいつる|ほしの光",
            note="「ほしわひ（干し）・まほし（欲し）・おほし（多し）・さほしか」を除外",
        ),
        TermRule(
            label="夢（ゆめ）",
            group="間接・就寝/夜",
            pattern=re.compile(r"夢|ゆめ"),
            pattern_desc=r"夢|ゆめ",
            note="恋歌・釈教歌・雑歌にも多い就寝/夜間シグナル",
        ),
        TermRule(
            label="枕（まくら）",
            group="間接・就寝/夜",
            pattern=re.compile(r"枕|まくら"),
            pattern_desc=r"枕|まくら",
            note="旅枕・手枕・草枕等の就寝/夜間シグナル",
        ),
    ]


def analyze_time_of_day(honka: Sequence[Poem]) -> TimeOfDayAnalysisResult:
    macro_totals = {m: 0 for m in MACRO_CATEGORIES}
    for p in honka:
        macro_totals[p.macro_category] += 1

    rules = build_time_signal_rules()
    signal_stats: list[TimeSignalStat] = []

    poem_any_hit: set[int] = set()
    poem_direct_hit: set[int] = set()

    for rule in rules:
        total_hits = 0
        k_hits = 0
        w_hits = 0
        macro_counts = {m: 0 for m in MACRO_CATEGORIES}
        form_counter: Counter[str] = Counter()
        is_direct = rule.group.startswith("直接")

        for idx, p in enumerate(honka):
            k_txt = rule.preprocessor(p.kotobagaki) if rule.preprocessor else p.kotobagaki
            w_txt = rule.preprocessor(p.waka_display) if rule.preprocessor else p.waka_display

            k_matches = rule.pattern.findall(k_txt)
            w_matches = rule.pattern.findall(w_txt)
            if k_matches:
                k_hits += 1
            if w_matches:
                w_hits += 1
            if k_matches or w_matches:
                total_hits += 1
                macro_counts[p.macro_category] += 1
                poem_any_hit.add(idx)
                if is_direct:
                    poem_direct_hit.add(idx)
                for m in k_matches + w_matches:
                    form_counter[m] += 1

        signal_stats.append(
            TimeSignalStat(
                label=rule.label,
                group=rule.group,
                pattern_desc=rule.pattern_desc,
                note=rule.note,
                total_hits=total_hits,
                kotobagaki_hits=k_hits,
                waka_hits=w_hits,
                macro_counts=macro_counts,
                matched_forms=form_counter.most_common(10),
            )
        )

    no_hit_by_macro = {m: 0 for m in MACRO_CATEGORIES}
    direct_only_no_hit_by_macro = {m: 0 for m in MACRO_CATEGORIES}
    for idx, p in enumerate(honka):
        if idx not in poem_any_hit:
            no_hit_by_macro[p.macro_category] += 1
        if idx not in poem_direct_hit:
            direct_only_no_hit_by_macro[p.macro_category] += 1

    # Reference raw noise counts for transparency
    raw_moon_total = sum(1 for p in honka if "月" in p.kotobagaki or "月" in p.waka_display)
    celestial_moon_total = next(s.total_hits for s in signal_stats if s.label.startswith("月"))
    calendar_only_moon_total = raw_moon_total - celestial_moon_total

    raw_asa_with_asomi = sum(
        1 for p in honka if "朝臣" in p.kotobagaki or "朝臣" in p.waka_display
    )
    raw_kure_seasonal = sum(
        1
        for p in honka
        if SEASONAL_KURE_RE.search(p.kotobagaki) or SEASONAL_KURE_RE.search(p.waka_display)
    )

    return TimeOfDayAnalysisResult(
        macro_totals=macro_totals,
        signal_stats=signal_stats,
        any_hit_count=len(poem_any_hit),
        no_hit_count=len(honka) - len(poem_any_hit),
        no_hit_by_macro=no_hit_by_macro,
        direct_only_any_hit_count=len(poem_direct_hit),
        direct_only_no_hit_count=len(honka) - len(poem_direct_hit),
        direct_only_no_hit_by_macro=direct_only_no_hit_by_macro,
        raw_moon_total=raw_moon_total,
        calendar_only_moon_total=calendar_only_moon_total,
        raw_asa_with_asomi_total=raw_asa_with_asomi,
        raw_kure_seasonal_total=raw_kure_seasonal,
    )


# ---------------------------------------------------------------------------
# Axis 4: Seasonal volume ranges & 5-quantile progression
# ---------------------------------------------------------------------------


def analyze_seasonal_progression(honka: Sequence[Poem]) -> SeasonProgressionResult:
    by_num: dict[int, Poem] = {p.number: p for p in honka if p.number is not None}
    seasons: list[SeasonSummary] = []

    for cat in SEASONAL_CATEGORIES:
        items = [p for p in honka if p.category == cat]
        items.sort(key=lambda p: p.number or 0)
        nums = [p.number for p in items if p.number is not None]
        start_num = min(nums)
        end_num = max(nums)
        is_contiguous = nums == list(range(start_num, end_num + 1))
        n = len(items)

        # Split into 5 equal-sized quantiles: indices [round(i*n/5), round((i+1)*n/5))
        quantile_ranges: list[tuple[str, int, int, int]] = []
        boundary_indices: list[tuple[str, int]] = []

        for q in range(5):
            lo = round(q * n / 5)
            hi = round((q + 1) * n / 5) - 1
            q_items = items[lo : hi + 1]
            q_label = f"区間{q + 1} ({q * 20}〜{(q + 1) * 20}%)"
            quantile_ranges.append(
                (q_label, q_items[0].number or 0, q_items[-1].number or 0, len(q_items))
            )
            boundary_indices.append((f"区間{q + 1}開始 ({q * 20}%)", lo))
        boundary_indices.append(("部立末尾 (100%)", n - 1))

        boundary_samples = [
            QuantileSample(
                position_label=pos_lbl,
                index_in_category=idx + 1,
                poem=items[idx],
            )
            for pos_lbl, idx in boundary_indices
        ]

        seasons.append(
            SeasonSummary(
                category=cat,
                volume=items[0].volume,
                count=n,
                start_number=start_num,
                end_number=end_num,
                is_contiguous=is_contiguous,
                quantile_ranges=quantile_ranges,
                boundary_samples=boundary_samples,
            )
        )

    # Detect notable 1-poem boundary shifts observed in the dataset metadata
    anomaly_specs: list[tuple[int, str]] = [
        (292, "部立は「夏歌」先頭だが、詞書は「弥生のつこもりの夜」（春歌下末尾の三月尽歌）"),
        (448, "部立は「秋歌上」先頭だが、詞書「おなし心を」で#447「なこしのはらへ」に続く夏祓歌"),
        (834, "部立は「冬歌」先頭だが、詞書は「九月晦日」（秋歌下末尾の暮秋歌）"),
        (1037, "部立は「賀歌」先頭だが、詞書は「しはすのつこもり」（冬歌末尾の歳暮歌）"),
    ]
    anomalies: list[BoundaryAnomaly] = []
    for num, desc in anomaly_specs:
        if num in by_num:
            anomalies.append(
                BoundaryAnomaly(
                    poem=by_num[num],
                    expected_context=desc,
                    next_poem=by_num.get(num + 1),
                )
            )

    return SeasonProgressionResult(seasons=seasons, boundary_anomalies=anomalies)


# ---------------------------------------------------------------------------
# Markdown report rendering
# ---------------------------------------------------------------------------


def render_markdown_report(
    input_path: Path,
    basic: BasicStatsResult,
    calendar: CalendarAnalysisResult,
    tod: TimeOfDayAnalysisResult,
    seasons: SeasonProgressionResult,
) -> str:
    lines: list[str] = []
    w = lines.append

    w("# 玉葉和歌集 探索的データ分析（EDA）レポート")
    w("")
    w(f"- **対象データ**: `{input_path}`（読み取り専用）")
    w("- **目的**: Bluesky Bot の要件定義・投稿フォーマット設計・タグ設計の根拠となる実データ統計と分布の可視化")
    w("- **分析方針**: タグ Enum の確定や分類済みデータ生成は行わず、原表記・部立・歌番号帯の実測値とデータ特性を報告する")
    w("")

    # =======================================================================
    # Section 1
    # =======================================================================
    w("## 1. 基本統計と投稿制約（Bluesky 300文字上限）")
    w("")
    w("### 1.1 総件数・除外候補・本歌の内訳")
    w("")
    w("| 区分 | 件数 | 全体比 |")
    w("| --- | ---: | ---: |")
    w(f"| **総件数（全レコード）** | **{basic.total_count:,}** | **100.00%** |")
    w(f"| 本歌（通常部立・20部立） | {basic.honka_count:,} | {pct_str(basic.honka_count, basic.total_count)} |")
    w(f"| 除外候補 合計（巻名: `（別巻）`） | {basic.excluded_total:,} | {pct_str(basic.excluded_total, basic.total_count)} |")
    for cat, cnt in basic.excluded_breakdown.items():
        w(f"| 　└ `{cat}` | {cnt:,} | {pct_str(cnt, basic.total_count)} |")
    w("")
    w(
        f"- 本歌の歌番号範囲: **{basic.honka_number_min} 〜 {basic.honka_number_max}**"
        f"（欠番: {len(basic.honka_missing_numbers)}件 / 重複: {len(basic.honka_duplicate_numbers)}件 — 1〜2800番が完全連番）"
    )
    w(f"- 除外候補48件は歌番号 `02801`〜`02848`（巻名 `（別巻）`）にまとまっている。")
    w("")

    w("#### 本歌の通常部立別件数（巻順）")
    w("")
    w("| 巻名 | 部立 | 件数 | 本歌比 |")
    w("| --- | --- | ---: | ---: |")
    for cat, cnt, vol in basic.category_counts:
        w(f"| {vol} | {cat} | {cnt:,} | {pct_str(cnt, basic.honka_count)} |")
    w("")

    w("### 1.2 本歌のフィールド充足状況・`notes` 実態・データ品質メモ")
    w("")
    w("| 項目（本歌2,800首対象） | 件数 | 本歌比 | 備考 |")
    w("| --- | ---: | ---: | --- |")
    w(
        f"| `kotobagaki` 空文字 | {basic.empty_kotobagaki_count:,} | "
        f"{pct_str(basic.empty_kotobagaki_count, basic.honka_count)} | 投稿時1行目省略対象 |"
    )
    w(
        f"| `kotobagaki` 非空 | {basic.honka_count - basic.empty_kotobagaki_count:,} | "
        f"{pct_str(basic.honka_count - basic.empty_kotobagaki_count, basic.honka_count)} | 詞書あり |"
    )
    w(
        f"| `notes` 保持件数 | {basic.notes_count:,} | "
        f"{pct_str(basic.notes_count, basic.honka_count)} | 除外候補の保持件数は0件 |"
    )
    w(
        f"| `author` 空文字（参考） | {basic.empty_author_count:,} | "
        f"{pct_str(basic.empty_author_count, basic.honka_count)} | よみ人しらず・前歌同作者省略等。投稿時の空表示対策要検討 |"
    )
    w(
        f"| `waka_display` に校異注記 `＊` あり（参考） | {basic.waka_with_variant_note_count:,} | "
        f"{pct_str(basic.waka_with_variant_note_count, basic.honka_count)} | 例: `＊２まきのを山はイ` 等の異本注記が本文に混在 |"
    )
    w(
        f"| `waka_display` に二字踊り字 `＋＋` あり（参考） | {basic.waka_with_odoriji_plus_count:,} | "
        f"{pct_str(basic.waka_with_odoriji_plus_count, basic.honka_count)} | 例: `おしみ＋＋て`、`あさな＋＋` 等 |"
    )
    w(
        f"| 欠字・外字記号 `■` あり（参考） | {basic.kotobagaki_with_missing_glyph_count:,} | "
        f"{pct_str(basic.kotobagaki_with_missing_glyph_count, basic.honka_count)} | 詞書・和歌中の判読不能/外字置換記号 |"
    )
    w("")

    w("#### `notes` キー種別と実例サンプル（最大10件）")
    w("")
    w("| `notes` キー名 | 件数 |")
    w("| --- | ---: |")
    for k, v in basic.notes_key_counts.items():
        w(f"| `{k}` | {v:,} |")
    w("")
    w(f"本歌の `notes` 保持歌29件のキーはすべて `左注原表記` のみ（内訳: 釈教歌・神祇歌などの霊夢・託宣・縁起の左注）。先頭10件の実例は以下の通り：")
    w("")
    w("| 歌番号 | 部立 | 作者 | キー | 内容（全文） |")
    w("| ---: | --- | --- | --- | --- |")
    for p in basic.notes_samples:
        notes_keys = ", ".join(p.notes.keys()) if p.notes else ""
        notes_body = " / ".join(
            " ".join(vals) for vals in (p.notes.values() if p.notes else [])
        )
        w(
            f"| {p.number} | {p.category} | {escape_md_cell(p.author or '（空）')} | "
            f"`{notes_keys}` | {escape_md_cell(notes_body)} |"
        )
    w("")

    w("### 1.3 仮フォーマットによる投稿文字数分布（Bluesky 300文字上限検証）")
    w("")
    w("仮フォーマット:")
    w("```text")
    w("{kotobagaki}")
    w("{waka_display}")
    w("— {author}（玉葉和歌集・{category}・{number}）")
    w("```")
    w("※ `kotobagaki` が空文字の場合は1行目および直後の改行を省略。文字数は Python `len()`（Unicodeコードポイント数。日本語BMP主体であり Bluesky の grapheme 制約とほぼ同値）で算出。")
    w("")

    w("| 対象 | 件数 | 最小 | 25%tile | 中央値 | 75%tile | 90%tile | 95%tile | 最大 | 平均 | 250文字超 | 300文字超 |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, dist in [
        ("本歌 全体", basic.length_all),
        ("うち 詞書あり", basic.length_with_kotobagaki),
        ("うち 詞書なし", basic.length_without_kotobagaki),
    ]:
        w(
            f"| {label} | {dist.count:,} | {dist.min_len} | {dist.p25:.1f} | {dist.median:.1f} | "
            f"{dist.p75:.1f} | {dist.p90:.1f} | {dist.p95:.1f} | {dist.max_len} | {dist.mean:.1f} | "
            f"{dist.over_250} ({pct_str(dist.over_250, dist.count)}) | "
            f"{dist.over_300} ({pct_str(dist.over_300, dist.count)}) |"
        )
    w("")

    w("#### 文字数帯ヒストグラム（本歌2,800首）")
    w("")
    w("| 文字数帯 | 件数 | 割合 |")
    w("| --- | ---: | ---: |")
    for band, cnt in basic.length_histogram:
        w(f"| {band} | {cnt:,} | {pct_str(cnt, basic.honka_count)} |")
    w("")

    w("#### 最長ワースト5件の実例")
    w("")
    for rank, sample in enumerate(basic.longest_samples, start=1):
        p = sample.poem
        w(
            f"##### {rank}位: 歌番号 {p.number}（{p.category} / 作者: {p.author or '（空）'}）"
            f" — 合計 **{sample.total_len}文字**（詞書 {sample.kotobagaki_len}文字 / 和歌 {sample.waka_len}文字）"
        )
        w("```text")
        w(sample.post_text)
        w("```")
        w("")

    # =======================================================================
    # Section 2
    # =======================================================================
    w("## 2. 暦・節気・年中行事の出現実数")
    w("")
    w("### 2.1 本歌における `kotobagaki` 完全一致頻出上位40件")
    w("")
    w(
        f"- 本歌の詞書非空件数: **{calendar.non_empty_kotobagaki_count:,}件**"
        f"（ユニーク文字列数: **{calendar.unique_kotobagaki_count:,}種** / 参考: 空文字は {basic.empty_kotobagaki_count:,}件）"
    )
    w("")
    w("| 順位 | `kotobagaki`（完全一致） | 件数 | 非空詞書比 |")
    w("| ---: | --- | ---: | ---: |")
    for idx, (k_text, cnt) in enumerate(calendar.top_kotobagaki, start=1):
        w(
            f"| {idx} | {escape_md_cell(k_text)} | {cnt:,} | "
            f"{pct_str(cnt, calendar.non_empty_kotobagaki_count)} |"
        )
    w("")

    w("### 2.2 暦・節気・年中行事・季節景物語の出現実数と部立内訳")
    w("")
    w(
        "詞書（`kotobagaki`）および和歌本文（`waka_display`）を対象に、漢字・歴史的仮名遣い・清濁無表記・踊り字等の原表記揺れを正規表現で集計した（同一歌で詞書・和歌の両方にヒットする場合は1首としてカウント）。"
        "単純部分一致による顕著な偽陽性（例: 仮名「きく」＝動詞「聞く」、仮名「むめ」＝「沈むめる」、官位「近江更衣」等）は除外している。"
    )
    w("")
    w("| 分類 | 項目 | 出現首数 | 詞書ヒット | 和歌ヒット | 実ヒット原表記（上位） | 部立内訳（上位） | 備考 |")
    w("| --- | --- | ---: | ---: | ---: | --- | --- | --- |")
    for st in calendar.term_stats:
        forms_str = ", ".join(f"`{f}`({c})" for f, c in st.matched_forms[:6]) or "—"
        cats_str = ", ".join(f"{cat}:{c}" for cat, c in st.category_breakdown[:5]) or "—"
        if len(st.category_breakdown) > 5:
            cats_str += f" 他{len(st.category_breakdown) - 5}部立"
        w(
            f"| {st.group} | {st.label} | {st.total_hits:,} | {st.kotobagaki_hits:,} | "
            f"{st.waka_hits:,} | {escape_md_cell(forms_str)} | {escape_md_cell(cats_str)} | "
            f"{escape_md_cell(st.note)} |"
        )
    w("")

    w("### 2.3 詞書から見られるその他の頻出行事・詠作機会・題名")
    w("")
    w("#### (a) 行事・詠作の場・題名キーワード別の出現首数（詞書内部分一致）")
    w("")
    w("| 区分 | キーワード群 | 詞書出現首数 | 代表詞書例 |")
    w("| --- | --- | ---: | --- |")
    for topic in calendar.extra_kotobagaki_topics:
        w(
            f"| {topic.category_group} | {escape_md_cell(topic.keyword)} | "
            f"{topic.count:,} | {escape_md_cell(topic.sample_kotobagaki)} |"
        )
    w("")

    w("#### (b) 詞書中の明示的な題表現（「〜の心を」「〜といふこと」「〜をよめる」等）上位30件")
    w("")
    w("| 順位 | 抽出題名 | 件数 | 順位 | 抽出題名 | 件数 |")
    w("| ---: | --- | ---: | ---: | --- | ---: |")
    dai_list = calendar.extracted_dai_top
    half = (len(dai_list) + 1) // 2
    for i in range(half):
        left_rank = i + 1
        left_dai, left_cnt = dai_list[i]
        right_idx = i + half
        if right_idx < len(dai_list):
            right_rank = right_idx + 1
            right_dai, right_cnt = dai_list[right_idx]
            w(
                f"| {left_rank} | {escape_md_cell(left_dai)} | {left_cnt} | "
                f"{right_rank} | {escape_md_cell(right_dai)} | {right_cnt} |"
            )
        else:
            w(f"| {left_rank} | {escape_md_cell(left_dai)} | {left_cnt} | | | |")
    w("")

    # =======================================================================
    # Section 3
    # =======================================================================
    w("## 3. 時間帯シグナルの出現実数と部立別分布")
    w("")
    w("### 3.1 3区分の定義と母数")
    w("")
    w("- **四季部**（6部立）: 春歌上・春歌下・夏歌・秋歌上・秋歌下・冬歌 — "
      f"**{tod.macro_totals['四季部']:,}首** ({pct_str(tod.macro_totals['四季部'], basic.honka_count)})")
    w("- **恋歌**（5部立）: 恋歌一〜五 — "
      f"**{tod.macro_totals['恋歌']:,}首** ({pct_str(tod.macro_totals['恋歌'], basic.honka_count)})")
    w("- **雑歌・その他**（9部立）: 賀歌・旅歌・雑歌一〜五・釈教歌・神祇歌 — "
      f"**{tod.macro_totals['雑歌・その他']:,}首** ({pct_str(tod.macro_totals['雑歌・その他'], basic.honka_count)})")
    w("")

    w("### 3.2 時間帯シグナル別クロス集計（本歌2,800首・詞書＋和歌本文）")
    w("")
    w(
        "各語とも原表記の揺れ（漢字・歴史的仮名遣い）を含めつつ、明らかな偽陽性を除外して集計した。"
        "なお、1首に複数の時間帯語が含まれる場合はそれぞれに計上している。"
    )
    w("")
    w("| 性質 | 時間帯シグナル | 合計首数 | 本歌比 | 詞書 | 和歌 | 四季部 | 恋歌 | 雑歌・その他 | 実ヒット原表記（上位） |")
    w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for st in tod.signal_stats:
        s_cnt = st.macro_counts["四季部"]
        l_cnt = st.macro_counts["恋歌"]
        z_cnt = st.macro_counts["雑歌・その他"]
        forms_str = ", ".join(f"`{f}`({c})" for f, c in st.matched_forms[:5]) or "—"
        w(
            f"| {st.group} | {st.label} | {st.total_hits:,} | {pct_str(st.total_hits, basic.honka_count)} | "
            f"{st.kotobagaki_hits:,} | {st.waka_hits:,} | "
            f"{s_cnt:,} ({pct_str(s_cnt, st.total_hits)}) | "
            f"{l_cnt:,} ({pct_str(l_cnt, st.total_hits)}) | "
            f"{z_cnt:,} ({pct_str(z_cnt, st.total_hits)}) | "
            f"{escape_md_cell(forms_str)} |"
        )
    w("")

    w("#### 偽陽性除外の定量メモ（Bot 判定ルール設計時の注意点）")
    w("")
    w(
        f"- **「月」の暦月ノイズ**: `月` を含む歌は全体で **{tod.raw_moon_total:,}首** あるが、"
        f"そのうち **{tod.calendar_only_moon_total:,}首** は暦月・期間表現（正月〜十二月・む月・さ月・神無月・五月雨・月日・年月等）のみであり、"
        f"天体の「月」は **{tod.raw_moon_total - tod.calendar_only_moon_total:,}首**。"
    )
    w(
        f"- **「朝」の官位ノイズ**: 詞書に `朝臣` を含む歌が **{tod.raw_asa_with_asomi_total:,}首** あり、単純一致では大量に誤爆する。"
        "また仮名「あさ」には浅き・麻・漁るが混在し、「けさ」には「さやけさ・露けさ・けさう（懸想）」が混在する。"
    )
    w(
        f"- **「暮」の季節末・動詞ノイズ**: 歳暮・暮春・暮秋・年の暮・春の暮・秋の暮等の季節末表現が **{tod.raw_kure_seasonal_total:,}首** あり、"
        "さらに仮名「くれ」には「院かくれさせ（崩御）・しくれ（時雨）・春くれは（来れば）・くれなゐ（紅）」が大量に混在する。"
    )
    w(
        "- **その他仮名ノイズ**: 「ほし（干し/欲し/多し）」「よひ（通ひ/迷ひ）」「よは（弱る/及ばぬ/齢）」「ゆふ（木綿/結ふ）」「よる（寄る）」は単純部分一致不可。"
    )
    w("")

    w("### 3.3 時間帯シグナルのカバレッジと非ヒット歌の割合")
    w("")
    w("| 集計範囲 | 対象区分 | 母数 | 1語以上ヒット | 非ヒット件数 | 非ヒット割合 |")
    w("| --- | --- | ---: | ---: | ---: | ---: |")
    w(
        f"| **全17シグナル（直接13＋間接4）** | **本歌 全体** | **{basic.honka_count:,}** | "
        f"**{tod.any_hit_count:,} ({pct_str(tod.any_hit_count, basic.honka_count)})** | "
        f"**{tod.no_hit_count:,}** | **{pct_str(tod.no_hit_count, basic.honka_count)}** |"
    )
    for m in MACRO_CATEGORIES:
        tot = tod.macro_totals[m]
        no_h = tod.no_hit_by_macro[m]
        yes_h = tot - no_h
        w(
            f"| 全17シグナル（直接13＋間接4） | 　└ {m} | {tot:,} | "
            f"{yes_h:,} ({pct_str(yes_h, tot)}) | {no_h:,} | {pct_str(no_h, tot)} |"
        )
    w(
        f"| 参考: 直接時間帯13語のみ（月・星・夢・枕を除く） | 本歌 全体 | {basic.honka_count:,} | "
        f"{tod.direct_only_any_hit_count:,} ({pct_str(tod.direct_only_any_hit_count, basic.honka_count)}) | "
        f"{tod.direct_only_no_hit_count:,} | {pct_str(tod.direct_only_no_hit_count, basic.honka_count)} |"
    )
    for m in MACRO_CATEGORIES:
        tot = tod.macro_totals[m]
        no_h = tod.direct_only_no_hit_by_macro[m]
        yes_h = tot - no_h
        w(
            f"| 参考: 直接時間帯13語のみ | 　└ {m} | {tot:,} | "
            f"{yes_h:,} ({pct_str(yes_h, tot)}) | {no_h:,} | {pct_str(no_h, tot)} |"
        )
    w("")

    # =======================================================================
    # Section 4
    # =======================================================================
    w("## 4. 四季部の歌番号帯と季節進行の俯瞰")
    w("")
    w("### 4.1 四季部6部立の歌番号範囲・件数一覧")
    w("")
    w("| 巻名 | 部立 | 歌番号範囲 | 件数 | 連番整合 | 均等5区間の歌番号帯（Q1〜Q5） |")
    w("| --- | --- | --- | ---: | :---: | --- |")
    total_seasonal = 0
    for s in seasons.seasons:
        total_seasonal += s.count
        q_summary = " / ".join(
            f"Q{i + 1}:{lo}–{hi}({cnt})"
            for i, (_, lo, hi, cnt) in enumerate(s.quantile_ranges)
        )
        w(
            f"| {s.volume} | {s.category} | {s.start_number} 〜 {s.end_number} | "
            f"{s.count:,} | {'OK' if s.is_contiguous else 'NG'} | {q_summary} |"
        )
    w(f"| **四季部 合計** | **6部立** | **1 〜 1036** | **{total_seasonal:,}** | **OK** | — |")
    w("")

    w("### 4.2 重要なデータ特性: 部立境界における1首オフセット現象")
    w("")
    w(
        "四季部と次巻の境界を確認したところ、元データ（国文研・二十一代集DB由来）において、"
        "**春歌下→夏歌、夏歌→秋歌上、秋歌下→冬歌、冬歌→賀歌** の4箇所で、"
        "直前部立の末尾（晦日・夏祓・歳暮）に相当する歌がちょうど1首ずつ後続部立の先頭に収録されている。"
        "歌番号帯ベースで季節マッピングを設計する際は、この境界1首の扱いに注意が必要である。"
    )
    w("")
    w("| 歌番号 | 収録部立 | 所見 | 詞書 | 和歌 | 直後歌（+1番）の詞書 |")
    w("| ---: | --- | --- | --- | --- | --- |")
    for anom in seasons.boundary_anomalies:
        p = anom.poem
        nxt_k = anom.next_poem.kotobagaki if anom.next_poem else "—"
        if len(nxt_k) > 30:
            nxt_k = nxt_k[:30] + "…"
        w(
            f"| {p.number} | {p.category} | {escape_md_cell(anom.expected_context)} | "
            f"{escape_md_cell(p.kotobagaki or '（空）')} | {escape_md_cell(p.waka_display)} | "
            f"#{anom.next_poem.number if anom.next_poem else ''}: {escape_md_cell(nxt_k or '（空）')} |"
        )
    w("")

    w("### 4.3 各部立の均等5区間境界サンプル（季節進行の俯瞰）")
    w("")
    w("各部立を均等5区間（0%, 20%, 40%, 60%, 80%, 末尾100%）に分割し、各境界点の代表歌を抽出した。")
    w("")
    for s in seasons.seasons:
        w(f"#### {s.category}（{s.volume}: 歌番号 {s.start_number}〜{s.end_number}、計 {s.count}首）")
        w("")
        w("| 境界位置 | 部立内順位 | 歌番号 | 作者 | 詞書 | 和歌 |")
        w("| --- | ---: | ---: | --- | --- | --- |")
        for bs in s.boundary_samples:
            p = bs.poem
            w(
                f"| {bs.position_label} | {bs.index_in_category}/{s.count} | {p.number} | "
                f"{escape_md_cell(p.author or '（空）')} | "
                f"{escape_md_cell(p.kotobagaki or '（空）')} | "
                f"{escape_md_cell(p.waka_display)} |"
            )
        w("")

    # =======================================================================
    # Section 5: Summary of observations for Bot design (factual synthesis)
    # =======================================================================
    w("## 5. Bot 要件定義・タグ設計に向けた実測ベースの所見まとめ")
    w("")
    w(
        f"1. **データクレンジング対象**: 全2,848件から `（別巻）` の除外候補48件を除いた本歌2,800首（歌番号1〜2800完全連番）を母集団とできる。"
        f"ただし、`author` 空文字（{basic.empty_author_count}件）、校異注記 `＊`（{basic.waka_with_variant_note_count}件）、"
        f"二字踊り字 `＋＋`（{basic.waka_with_odoriji_plus_count}件）、欠字 `■`（{basic.kotobagaki_with_missing_glyph_count}件）、"
        f"`notes` 左注（{basic.notes_count}件）の表示ポリシーを決める必要がある。"
    )
    if basic.length_all.over_300 == 0 and basic.length_all.over_250 == 0:
        w(
            f"2. **Bluesky 300文字上限への影響**: 仮フォーマットの中央値は **{basic.length_all.median:.1f}文字**、"
            f"95%tileでも **{basic.length_all.p95:.1f}文字**、最大 **{basic.length_all.max_len}文字** であり、"
            f"**250文字超・300文字超はいずれも 0件**。仮フォーマット単体では本歌2,800首すべてが切り詰めなしで Bluesky 上限に収まる。"
            f"ただし将来的に `notes`（左注・最長100字超）やハッシュタグ・現代語訳を同一ポストに付加する場合は、"
            f"最長歌（229文字・残余71文字）付近で300文字を超過し得るため、付加要素を含めた文字数ガード設計が望ましい。"
        )
    else:
        w(
            f"2. **Bluesky 300文字上限への影響**: 仮フォーマットの中央値は **{basic.length_all.median:.1f}文字**、"
            f"95%tileでも **{basic.length_all.p95:.1f}文字** だが、"
            f"**250文字超が {basic.length_all.over_250}件、300文字超が {basic.length_all.over_300}件**（最大 **{basic.length_all.max_len}文字**）存在する。"
            "超過歌については詞書の省略・トリミングまたはスレッド分割仕様が必要になる。"
        )
    w(
        "3. **暦・行事・季節の分布**: 玉葉和歌集は景物（梅・鶯・柳・桜・郭公・五月雨・萩荻・雁・鹿・紅葉・時雨・雪等）と"
        "主要行事（元日/む月・子日・若菜・端午/あやめ・七夕・八月十五夜・九月十三夜・菊・夏祓・歳暮/除夜等）が豊富である一方、"
        "二十四節気の一部（冬至=0件）や特定行事（仏名=1件・正月白馬/踏歌=0件）は極小または0件。"
        "また四季部は歌番号順に季節が精緻に進行するため、語彙ベースと歌番号位置ベースの併用根拠が明確に確認できた（境界1首オフセット4箇所への配慮が必須）。"
    )
    w(
        f"4. **時間帯シグナルの偏りと表記揺れ**: 全17シグナルで約 **{pct_str(tod.any_hit_count, basic.honka_count)}**"
        f"（直接時間帯13語のみで **{pct_str(tod.direct_only_any_hit_count, basic.honka_count)}**）をカバーできる一方、"
        f"昼のシグナルはわずか **3首** と極端に少なく、夕・暮・夜・月・暁に大きく偏る。"
        f"また「月（暦月ノイズ {tod.calendar_only_moon_total}首）」「朝（朝臣ノイズ {tod.raw_asa_with_asomi_total}首）」"
        f"「暮（季節末ノイズ {tod.raw_kure_seasonal_total}首）」等の偽陽性対策が不可欠である。"
    )
    w("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = Path(__file__).resolve().parent.parent / "data" / "gyokuyoshu.json"
    default_output = Path.home() / "agy_gyokuyoshu_eda_report.md"

    parser = argparse.ArgumentParser(
        description="Run EDA on Gyokuyoshu JSON and output a Markdown report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=f"Path to gyokuyoshu.json (default: {default_input})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Path to output Markdown report (default: {default_output})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_path: Path = args.input.expanduser().resolve()
    output_path: Path = args.output.expanduser().resolve()

    try:
        poems = load_poems(input_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] Failed to load dataset: {exc}", file=sys.stderr)
        return 1

    honka = [p for p in poems if not p.is_excluded]
    if not honka:
        print("[ERROR] No non-excluded (honka) records found in dataset.", file=sys.stderr)
        return 1

    basic_res = analyze_basic_stats(poems)
    calendar_res = analyze_calendar(honka)
    tod_res = analyze_time_of_day(honka)
    seasons_res = analyze_seasonal_progression(honka)

    report_md = render_markdown_report(
        input_path=input_path,
        basic=basic_res,
        calendar=calendar_res,
        tod=tod_res,
        seasons=seasons_res,
    )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_md, encoding="utf-8")
    except OSError as exc:
        print(f"[ERROR] Failed to write report to {output_path}: {exc}", file=sys.stderr)
        return 1

    size_bytes = output_path.stat().st_size
    print(f"EDA completed successfully.")
    print(f"  Input : {input_path} ({len(poems)} total, {len(honka)} honka)")
    print(f"  Output: {output_path} ({size_bytes:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
