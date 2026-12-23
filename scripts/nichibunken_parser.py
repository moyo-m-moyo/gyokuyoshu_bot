#!/usr/bin/env python3
"""Fetch (once, cache-first), decode, and parse the Nichibunken Gyokuyoshu HTML.

Target page:
    https://lapis.nichibun.ac.jp/waka/waka_i016.html

This module uses only the Python 3 standard library. Downloaded data is strictly
for local verification and crosschecking against the NIJL dataset.
"""

from __future__ import annotations

import codecs
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Final, Sequence

DEFAULT_NICHIBUNKEN_URL: Final[str] = (
    "https://lapis.nichibun.ac.jp/waka/waka_i016.html"
)
DEFAULT_CACHE_PATH: Final[Path] = Path(
    "data/reference/nichibunken_waka_i016.html"
)
DEFAULT_USER_AGENT: Final[str] = (
    "gyokuyoshu-bot-crosscheck/1.0 (local research verification; single fetch)"
)

CLAUSE_SEPARATOR: Final[str] = "\u2212"  # MINUS SIGN '−'
CANDIDATE_ENCODINGS: Final[tuple[str, ...]] = (
    "utf-8",
    "euc-jp",
    "cp932",
    "shift_jis",
    "iso-2022-jp",
)

RE_META_CHARSET: Final[re.Pattern[str]] = re.compile(
    r"""<meta\b[^>]*\bcharset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
RE_AUTHOR_WITH_CODE: Final[re.Pattern[str]] = re.compile(
    r"^(.*?)[ \t\u3000]*\((\d+)\)$"
)
RE_ALT_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"異同資料句番号[：:]\s*(\d+)"
)
RE_SECTION_ANCHOR: Final[re.Pattern[str]] = re.compile(r"^i016-\d{3}$")


class NichibunkenParseError(Exception):
    """Raised when Nichibunken HTML cannot be fetched, decoded, or parsed."""


@dataclass(frozen=True)
class NichibunkenEntry:
    """Single poem record extracted from the Nichibunken Gyokuyoshu HTML."""

    number: int
    number_raw: str
    section_id: str
    section_title: str
    anchor_id: str
    author_raw: str
    author_name: str
    author_code: str
    waka_kana: str
    waka_clauses: tuple[str, ...]
    alt_number: int | None
    alt_number_raw: str | None


@dataclass(frozen=True)
class SectionRange:
    """Number range and count for one volume/section in Nichibunken HTML."""

    section_id: str
    section_title: str
    start_number: int
    end_number: int
    count: int


@dataclass(frozen=True)
class NichibunkenParseSummary:
    """Aggregate verification metadata for parsed Nichibunken entries."""

    encoding: str
    meta_charset: str | None
    byte_size: int
    total_entries: int
    min_number: int | None
    max_number: int | None
    missing_numbers: tuple[int, ...]
    duplicate_numbers: tuple[int, ...]
    section_ranges: tuple[SectionRange, ...]
    alt_number_count: int
    no_alt_number_count: int
    author_code_999_count: int
    author_code_000_count: int


@dataclass(frozen=True)
class NichibunkenDataset:
    """Parsed Nichibunken dataset with lookup indices and summary statistics."""

    source_path: Path
    entries: tuple[NichibunkenEntry, ...]
    summary: NichibunkenParseSummary
    by_number: dict[int, NichibunkenEntry]
    by_alt_number: dict[int, NichibunkenEntry]


def fetch_nichibunken_html(
    url: str = DEFAULT_NICHIBUNKEN_URL,
    cache_path: Path = DEFAULT_CACHE_PATH,
    timeout_seconds: float = 30.0,
) -> tuple[Path, bool]:
    """Fetch Nichibunken HTML once and store raw bytes to `cache_path`.

    If `cache_path` already exists and is non-empty, no HTTP request is issued.

    Returns:
        `(cache_path, downloaded)` where `downloaded` is True only if a network
        download was performed.
    """
    if cache_path.exists():
        if not cache_path.is_file():
            raise NichibunkenParseError(
                f"キャッシュパスが通常ファイルではありません: {cache_path}"
            )
        if cache_path.stat().st_size > 0:
            return cache_path, False

    request = urllib.request.Request(
        url,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise NichibunkenParseError(
            f"日文研HTMLの取得に失敗しました ({url}): {exc}"
        ) from exc

    if not raw_bytes:
        raise NichibunkenParseError(
            f"日文研HTMLのレスポンスが空でした ({url})"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    try:
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(cache_path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise NichibunkenParseError(
            f"キャッシュファイルの保存に失敗しました ({cache_path}): {exc}"
        ) from exc

    return cache_path, True


def extract_meta_charset(raw_bytes: bytes) -> str | None:
    """Extract declared charset from an HTML `<meta>` tag in the header."""
    head_ascii = raw_bytes[:4096].decode("ascii", errors="ignore")
    match = RE_META_CHARSET.search(head_ascii)
    if not match:
        return None
    return match.group(1).strip()


def _normalize_encoding_name(name: str) -> str | None:
    """Resolve an encoding alias to a canonical Python codec name."""
    try:
        return codecs.lookup(name).name
    except LookupError:
        return None


def detect_and_decode_html(raw_bytes: bytes) -> tuple[str, str, str | None]:
    """Detect encoding from `<meta>` tag plus strict decoding verification.

    Returns:
        `(decoded_text, chosen_encoding, meta_charset)`
    """
    if not raw_bytes:
        raise NichibunkenParseError("空のバイト列はデコードできません")

    meta_charset = extract_meta_charset(raw_bytes)
    candidates: list[str] = []

    if meta_charset:
        norm_meta = _normalize_encoding_name(meta_charset)
        if norm_meta:
            candidates.append(norm_meta)
            # Shift_JIS pages in Japan often contain CP932 extensions.
            if norm_meta == "shift_jis":
                candidates.append("cp932")

    for enc in CANDIDATE_ENCODINGS:
        norm = _normalize_encoding_name(enc)
        if norm and norm not in candidates:
            candidates.append(norm)

    decode_errors: list[str] = []
    for enc in candidates:
        try:
            text = raw_bytes.decode(enc, errors="strict")
        except UnicodeDecodeError as exc:
            decode_errors.append(f"{enc}: {exc}")
            continue
        if "<html" in text[:1024].lower() or "<table" in text.lower():
            return text, enc, meta_charset
        # Even for minimal test HTML fragments, strict decode without U+FFFD suffices.
        if "\ufffd" not in text:
            return text, enc, meta_charset

    joined_errors = "; ".join(decode_errors)
    raise NichibunkenParseError(
        f"HTMLの文字コード判定・デコードに失敗しました (meta={meta_charset!r}): "
        f"{joined_errors}"
    )


def parse_author_field(author_raw: str) -> tuple[str, str]:
    """Split Nichibunken author display like `'貫之　(035)'` into `(name, code)`."""
    cleaned = " ".join(author_raw.replace("\r", " ").replace("\n", " ").split())
    match = RE_AUTHOR_WITH_CODE.match(cleaned)
    if not match:
        raise NichibunkenParseError(
            f"作者表記から作者コードを抽出できませんでした: {author_raw!r}"
        )
    name = match.group(1).strip(" \t\u3000")
    code = match.group(2)
    return name, code


class _NichibunkenHTMLParser(HTMLParser):
    """Stateful stdlib HTMLParser for Nichibunken waka anthology pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.entries: list[NichibunkenEntry] = []

        self._pending_section_id: str = ""
        self._current_section_id: str = ""
        self._current_section_title: str = ""
        self._in_h2: bool = False
        self._h2_buf: list[str] = []

        self._in_poem_table: bool = False
        self._td_index: int = -1
        self._in_td: bool = False
        self._num_buf: list[str] = []
        self._poem_anchor: str = ""

        self._in_div: bool = False
        self._div_buf: list[str] = []
        self._poem_divs: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag_lower = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag_lower == "a":
            name_val = attr_map.get("name", "").strip()
            if name_val:
                if self._in_poem_table:
                    self._poem_anchor = name_val
                elif RE_SECTION_ANCHOR.match(name_val):
                    self._pending_section_id = name_val
            return

        if tag_lower == "h2":
            self._in_h2 = True
            self._h2_buf = []
            return

        if tag_lower == "table":
            if (
                attr_map.get("width") == "650"
                and attr_map.get("border") == "2"
            ):
                self._in_poem_table = True
                self._td_index = -1
                self._in_td = False
                self._num_buf = []
                self._poem_anchor = ""
                self._poem_divs = []
            return

        if self._in_poem_table:
            if tag_lower == "td":
                self._td_index += 1
                self._in_td = True
            elif tag_lower == "div" and self._td_index == 1:
                self._in_div = True
                self._div_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()

        if tag_lower == "h2" and self._in_h2:
            self._in_h2 = False
            title = "".join(self._h2_buf).strip()
            if title:
                self._current_section_title = title
                self._current_section_id = self._pending_section_id
            return

        if not self._in_poem_table:
            return

        if tag_lower == "div" and self._in_div:
            self._in_div = False
            self._poem_divs.append("".join(self._div_buf).strip())
            self._div_buf = []
        elif tag_lower == "td" and self._in_td:
            self._in_td = False
        elif tag_lower == "table":
            self._finalize_poem_table()
            self._in_poem_table = False

    def handle_data(self, data: str) -> None:
        if self._in_h2:
            self._h2_buf.append(data)
        elif self._in_poem_table:
            if self._in_td and self._td_index == 0:
                self._num_buf.append(data)
            elif self._in_div:
                self._div_buf.append(data)

    def _finalize_poem_table(self) -> None:
        number_raw = "".join(self._num_buf).strip()
        if not number_raw or not number_raw.isdigit():
            raise NichibunkenParseError(
                f"歌番号セルが数値ではありません: {number_raw!r}"
            )
        number = int(number_raw)

        if len(self._poem_divs) < 3:
            raise NichibunkenParseError(
                f"歌番号 {number_raw} の div 要素数が不足しています: "
                f"{len(self._poem_divs)}"
            )

        author_raw = " ".join(self._poem_divs[1].split())
        author_name, author_code = parse_author_field(author_raw)

        waka_kana = "".join(self._poem_divs[2].split())
        if not waka_kana:
            raise NichibunkenParseError(
                f"歌番号 {number_raw} のかな本文が空です"
            )
        waka_clauses = tuple(
            part for part in waka_kana.split(CLAUSE_SEPARATOR) if part
        )

        alt_number: int | None = None
        alt_number_raw: str | None = None
        if len(self._poem_divs) >= 4:
            alt_text = " ".join(self._poem_divs[3].split())
            alt_match = RE_ALT_NUMBER.search(alt_text)
            if alt_match:
                alt_number_raw = alt_match.group(1)
                alt_number = int(alt_number_raw)

        self.entries.append(
            NichibunkenEntry(
                number=number,
                number_raw=number_raw,
                section_id=self._current_section_id,
                section_title=self._current_section_title,
                anchor_id=self._poem_anchor,
                author_raw=author_raw,
                author_name=author_name,
                author_code=author_code,
                waka_kana=waka_kana,
                waka_clauses=waka_clauses,
                alt_number=alt_number,
                alt_number_raw=alt_number_raw,
            )
        )


def parse_nichibunken_html(html_text: str) -> list[NichibunkenEntry]:
    """Parse decoded Nichibunken HTML into structured `NichibunkenEntry` items."""
    parser = _NichibunkenHTMLParser()
    parser.feed(html_text)
    parser.close()
    if not parser.entries:
        raise NichibunkenParseError(
            "日文研HTMLから和歌エントリを1件も抽出できませんでした"
        )
    return parser.entries


def summarize_entries(
    entries: Sequence[NichibunkenEntry],
    encoding: str,
    meta_charset: str | None,
    byte_size: int,
) -> NichibunkenParseSummary:
    """Compute counts, number range, gaps, duplicates, and section ranges."""
    if not entries:
        return NichibunkenParseSummary(
            encoding=encoding,
            meta_charset=meta_charset,
            byte_size=byte_size,
            total_entries=0,
            min_number=None,
            max_number=None,
            missing_numbers=(),
            duplicate_numbers=(),
            section_ranges=(),
            alt_number_count=0,
            no_alt_number_count=0,
            author_code_999_count=0,
            author_code_000_count=0,
        )

    numbers = [entry.number for entry in entries]
    min_num = min(numbers)
    max_num = max(numbers)
    counts = Counter(numbers)
    duplicates = tuple(sorted(num for num, cnt in counts.items() if cnt > 1))
    num_set = set(numbers)
    missing = tuple(n for n in range(min_num, max_num + 1) if n not in num_set)

    section_ranges: list[SectionRange] = []
    grouped: list[tuple[str, str, list[int]]] = []
    for entry in entries:
        if (
            not grouped
            or grouped[-1][0] != entry.section_id
            or grouped[-1][1] != entry.section_title
        ):
            grouped.append((entry.section_id, entry.section_title, [entry.number]))
        else:
            grouped[-1][2].append(entry.number)

    for sec_id, sec_title, sec_nums in grouped:
        section_ranges.append(
            SectionRange(
                section_id=sec_id,
                section_title=sec_title,
                start_number=min(sec_nums),
                end_number=max(sec_nums),
                count=len(sec_nums),
            )
        )

    alt_count = sum(1 for e in entries if e.alt_number is not None)
    code_999_count = sum(1 for e in entries if e.author_code == "999")
    code_000_count = sum(1 for e in entries if e.author_code == "000")

    return NichibunkenParseSummary(
        encoding=encoding,
        meta_charset=meta_charset,
        byte_size=byte_size,
        total_entries=len(entries),
        min_number=min_num,
        max_number=max_num,
        missing_numbers=missing,
        duplicate_numbers=duplicates,
        section_ranges=tuple(section_ranges),
        alt_number_count=alt_count,
        no_alt_number_count=len(entries) - alt_count,
        author_code_999_count=code_999_count,
        author_code_000_count=code_000_count,
    )


def load_nichibunken_dataset(
    cache_path: Path = DEFAULT_CACHE_PATH,
    url: str = DEFAULT_NICHIBUNKEN_URL,
    allow_fetch: bool = False,
) -> NichibunkenDataset:
    """Load, decode, parse, and index the cached Nichibunken HTML."""
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        if allow_fetch:
            fetch_nichibunken_html(url=url, cache_path=cache_path)
        else:
            raise NichibunkenParseError(
                f"ローカルキャッシュが存在しません: {cache_path}"
            )

    try:
        raw_bytes = cache_path.read_bytes()
    except OSError as exc:
        raise NichibunkenParseError(
            f"キャッシュファイルの読み込みに失敗しました ({cache_path}): {exc}"
        ) from exc

    html_text, encoding, meta_charset = detect_and_decode_html(raw_bytes)
    entries = parse_nichibunken_html(html_text)
    summary = summarize_entries(
        entries=entries,
        encoding=encoding,
        meta_charset=meta_charset,
        byte_size=len(raw_bytes),
    )

    by_number: dict[int, NichibunkenEntry] = {}
    by_alt_number: dict[int, NichibunkenEntry] = {}
    for entry in entries:
        by_number[entry.number] = entry
        if entry.alt_number is not None:
            by_alt_number[entry.alt_number] = entry

    return NichibunkenDataset(
        source_path=cache_path,
        entries=tuple(entries),
        summary=summary,
        by_number=by_number,
        by_alt_number=by_alt_number,
    )
