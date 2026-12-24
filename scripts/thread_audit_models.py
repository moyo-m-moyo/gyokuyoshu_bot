#!/usr/bin/env python3
"""Data models, constants, and exceptions for the Gyokuyoshu thread audit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

EXCLUDED_VOLUME: Final[str] = "（別巻）"
NOTES_TEXT_KEY: Final[str] = "左注原表記"
EXPECTED_HONKA_COUNT: Final[int] = 2800

DEFAULT_NIJL_PATH: Final[Path] = Path("data/gyokuyoshu.json")
DEFAULT_OVERRIDES_PATH: Final[Path] = Path("data/cleansing_overrides.json")
DEFAULT_REPORT_PATH: Final[Path] = (
    Path.home() / "agy_gyokuyoshu_thread_audit.md"
)

# Mapping from Nichibunken section titles (巻一〜巻二十) to canonical NIJL volume/category.
# Note: Nichibunken's `玉葉集　異本歌` (e.g. NIJL #665) is intentionally omitted so NIJL #665
# retains its honka placement (`玉葉和歌集巻第五`, `秋歌下`).
NB_SECTION_TO_NIJL_VOL_CAT: Final[dict[str, tuple[str, str]]] = {
    "玉葉集　巻一：春上": ("玉葉和歌集巻第一", "春歌上"),
    "玉葉集　巻二：春下": ("玉葉和歌集巻第二", "春歌下"),
    "玉葉集　巻三：夏": ("玉葉和歌集巻第三", "夏歌"),
    "玉葉集　巻四：秋上": ("玉葉和歌集巻第四", "秋歌上"),
    "玉葉集　巻五：秋下": ("玉葉和歌集巻第五", "秋歌下"),
    "玉葉集　巻六：冬": ("玉葉和歌集巻第六", "冬歌"),
    "玉葉集　巻七：賀": ("玉葉和歌集巻第七", "賀歌"),
    "玉葉集　巻八：旅": ("玉葉和歌集巻第八", "旅歌"),
    "玉葉集　巻九：恋一": ("玉葉和歌集巻第九", "恋歌一"),
    "玉葉集　巻十：恋二": ("玉葉和歌集巻第十", "恋歌二"),
    "玉葉集　巻十一：恋三": ("玉葉和歌集巻第十一", "恋歌三"),
    "玉葉集　巻十二：恋四": ("玉葉和歌集巻第十二", "恋歌四"),
    "玉葉集　巻十三：恋五": ("玉葉和歌集巻第十三", "恋歌五"),
    "玉葉集　巻十四：雑一": ("玉葉和歌集巻第十四", "雑歌一"),
    "玉葉集　巻十五：雑二": ("玉葉和歌集巻第十五", "雑歌二"),
    "玉葉集　巻十六：雑三": ("玉葉和歌集巻第十六", "雑歌三"),
    "玉葉集　巻十七：雑四": ("玉葉和歌集巻第十七", "雑歌四"),
    "玉葉集　巻十八：雑五": ("玉葉和歌集巻第十八", "雑歌五"),
    "玉葉集　巻十九：釈教": ("玉葉和歌集巻第十九", "釈教歌"),
    "玉葉集　巻二十：神祇": ("玉葉和歌集巻第二十", "神祇歌"),
}

# Category 1: Unambiguous head-of-kotobagaki return / anaphoric response patterns
RE_CAT1_RETURN_EXACT: Final[re.Pattern[str]] = re.compile(
    r"^(?:御?(?:返し|かへし|かえし))$"
)
RE_CAT1_RETURN_WITH_NOTE: Final[re.Pattern[str]] = re.compile(
    r"^(?:御?(?:返し|かへし|かえし))、"
)
RE_CAT1_ANAPHORIC_START: Final[re.Pattern[str]] = re.compile(
    r"^(?:これをみて返し|是をみて返し|これを見て返し|此歌の返し|此返事に|この返事に|"
    r"此歌をきゝて|此歌を聞て|これをきゝて|是をきゝて|これをみて|是をみて|これを見て|"
    r"此歌を見て|此歌をみて|又御?(?:返し|かへし|かえし)|また御?(?:返し|かへし|かえし))"
)

# Broad return / response keywords scanned across kotobagaki and notes
RE_EXPLICIT_RETURN_WORD: Final[re.Pattern[str]] = re.compile(
    r"(御?返し|御?かへし|御?かえし|御?返事|御?返こと|御返|御?かへりこと|御?かへり事|御?返りこと|御?返り事)"
)
RE_RESPONSE_CHORUS_WORD: Final[re.Pattern[str]] = re.compile(
    r"(此歌をきゝて|これをきゝて|是をきゝて|これをみて|是をみて|これを見て|此歌を見て|此歌をみて|"
    r"和して|和し|御和|こたへ|答へ|答て)"
)

# Non-reply morphological false hits for 返し/かへし/こたへ (e.g. 宮仕へし, returning physical items/people)
RE_NON_REPLY_FALSE_HIT: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:みや|宮)つかへし|"
    r"(?:扇|はこ|箱|念珠|物|人|ともなへる人)[^。]*?(?:返し|かへし)(?:つかは|給は|をくり|やり|侍)|"
    r"暁かへし侍|とりかへす|取返し|とはぬとこたへ|過ぬとこたへ|とこたへけれは)"
)

# Quoted waka inside kotobagaki or notes (slash-delimited)
RE_QUOTED_WAKA: Final[re.Pattern[str]] = re.compile(r"／[^／]+／")
# Topic / classical-phrase quotes using `/` that are NOT gift-exchange replies
RE_NON_EXCHANGE_QUOTE_TOPIC: Final[re.Pattern[str]] = re.compile(
    r"(?:一句を題にて|ふるき歌のことはにて|六帖題にて|といひけんも思ひ出られて|とよみ侍ける事を思ひつゝけて)"
)

# Mid-sentence reply nouns (返事/御返事/かへりこと/返こと)
RE_MID_REPLY_NOUN: Final[re.Pattern[str]] = re.compile(
    r"(御?返事|御?返こと|御?かへりこと|御?かへり事|御?返りこと|御?返り事)"
)

# Post-return continuation cue (checking for 3+ poem chains)
RE_POST_RETURN_CHAIN_CUE: Final[re.Pattern[str]] = re.compile(
    r"(?:^(?:又|また|おなし|同し|同じ|これ|是|此|其)|又)"
)

# Auxiliary check: personal send/gift verbs in previous poem's kotobagaki
RE_PERSONAL_SEND_VERB: Final[re.Pattern[str]] = re.compile(
    r"(つかはし|をくり|送り|申ける|申侍ける|申つかは|申をくり|きこえ|たまはせ|給はせ|"
    r"仰つかは|いひつかは|いひをくり|いひやり|とふらひ|奉らせ|まいらすとて|さしをかせ)"
)
RE_FORMAL_SUBMISSION: Final[re.Pattern[str]] = re.compile(
    r"(百首|五十首|三十首|十首|千首|屏風|歌合|供養|一品経|講せら)"
)
# Contextual response cue in the immediately following poem by a different author
RE_AUX_FOLLOWING_CUE: Final[re.Pattern[str]] = re.compile(
    r"(?:^$|^(?:おなし|同し|同じ|又|また|これ|是|此|其|かくて|さて|なを|猶)|"
    r"(?:きゝて|聞て|聞きて|みて|見て|侍けれは|けれは|給けれは|たまひけれは)$)"
)


class ThreadAuditError(Exception):
    """Raised when input files cannot be loaded or audit preconditions fail."""


@dataclass(frozen=True)
class PoemRecord:
    """Single Gyokuyoshu honka poem enriched with corrected volume and resolved author."""

    number: int
    raw_volume: str
    raw_category: str
    volume: str
    category: str
    volume_corrected: bool
    raw_author: str
    author: str
    author_inherited: bool
    kotobagaki: str
    waka_display: str
    notes_text: str
    has_notes: bool

    @property
    def short_volume_label(self) -> str:
        """Compact label such as `巻第十一 恋歌三`."""
        vol_short = self.volume.replace("玉葉和歌集", "")
        return f"{vol_short} {self.category}"

    @property
    def author_display(self) -> str:
        """Human-readable author notation preserving inheritance/empty status."""
        if not self.author:
            return "（作者表記なし）"
        if self.author_inherited:
            return f"{self.author}（前歌継承）"
        return self.author


@dataclass(frozen=True)
class ThreadGroup:
    """Category 1: Confirmed parent-child(ren) reply thread chain."""

    thread_id: str
    poems: tuple[PoemRecord, ...]
    match_rules: tuple[str, ...]
    raw_volume_boundary_crossed: bool
    corrected_volume_boundary_crossed: bool
    notes_poem_numbers: tuple[int, ...]
    empty_author_poem_numbers: tuple[int, ...]
    remark: str

    @property
    def chain_length(self) -> int:
        return len(self.poems)

    @property
    def parent(self) -> PoemRecord:
        return self.poems[0]

    @property
    def children(self) -> tuple[PoemRecord, ...]:
        return self.poems[1:]


@dataclass(frozen=True)
class StandaloneReturnCandidate:
    """Category 2: Self-contained return/response poem that must NOT be linked to prev."""

    poem: PoemRecord
    prev_poem: PoemRecord | None
    subtype: str
    matched_signals: tuple[str, ...]
    quoted_excerpt: str
    remark: str


@dataclass(frozen=True)
class GrayCandidate:
    """Category 3: Ambiguous / boundary / auxiliary candidate requiring manual check."""

    poem: PoemRecord
    prev_poem: PoemRecord | None
    subtype: str
    matched_signals: tuple[str, ...]
    crosses_corrected_volume: bool
    crosses_raw_volume: bool
    is_cat1_parent: bool
    remark: str


@dataclass(frozen=True)
class VolumeBoundaryAuditRow:
    """Verification record for one corrected volume boundary."""

    boundary_index: int
    prev_poem: PoemRecord
    curr_poem: PoemRecord
    has_signal: bool
    signal_note: str


@dataclass(frozen=True)
class PoolImpactStats:
    """Aggregate statistics and lottery-pool impact metrics."""

    total_honka: int
    volume_corrected_count: int
    notes_total_count: int
    cat1_thread_count: int
    cat1_poem_count: int
    cat1_child_poem_count: int
    chain_len_2_count: int
    chain_len_3_count: int
    chain_len_4plus_count: int
    cat1_notes_conflict_count: int
    cat1_empty_author_count: int
    cat1_raw_boundary_crossed_count: int
    cat1_corrected_boundary_crossed_count: int
    standalone_pool_count: int
    lottery_pool_count: int
    cat2_count: int
    cat2_subtype_counts: tuple[tuple[str, int], ...]
    cat3_count: int
    cat3_subtype_counts: tuple[tuple[str, int], ...]
    aux_personal_send_diff_author_total: int


@dataclass(frozen=True)
class ThreadAuditResult:
    """Complete output of the Gyokuyoshu thread audit."""

    nijl_path: Path
    overrides_path: Path
    nb_cache_path: Path
    stats: PoolImpactStats
    cat1_threads: tuple[ThreadGroup, ...]
    cat2_candidates: tuple[StandaloneReturnCandidate, ...]
    cat3_candidates: tuple[GrayCandidate, ...]
    non_exchange_quote_poems: tuple[PoemRecord, ...]
    boundary_rows: tuple[VolumeBoundaryAuditRow, ...]
