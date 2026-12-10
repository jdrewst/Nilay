"""Parsers for raw .md, .txt, and .csv TagLish journal files."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from src.ingestion.date_parser import (
    extract_date_from_filename,
    extract_date_from_text,
    month_from_date,
)
from src.ingestion.hasher import compute_content_hash
from src.ingestion.models import IngestBatch, ParsedEntry
from src.nlp.preprocess import count_words, normalize_taglish_text

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".csv"}

# Markdown heading lines (#, ##, ###)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,3}\s+(.+?)\s*$")
# Horizontal rule separators (---, ***, ===)
_HR_RE = re.compile(r"^\s*(?:[-*_]{3,}|={3,})\s*$")
# Plain-text date header lines like "2026-11-01", "Date: 2026-11-01 - Title", "[Nov 1, 2026]"
_TXT_DATE_PREFIX_RE = re.compile(
    r"^\s*(?:date\s*[:\-]\s*|entry\s*[:\-]\s*|\[)?(.+?)(?:\])?\s*$",
    re.IGNORECASE,
)

_CSV_DATE_CANDIDATES = ("date", "entry_date", "created_at", "timestamp", "day", "petsa")
_CSV_TEXT_CANDIDATES = (
    "text",
    "entry",
    "content",
    "body",
    "journal",
    "note",
    "notes",
    "log",
    "message",
)
_CSV_TITLE_CANDIDATES = ("title", "heading", "subject", "summary", "pamagat")


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_title_from_heading(heading: str, extracted_date: str | None) -> str | None:
    cleaned = heading.strip()
    if not cleaned:
        return None
    if extracted_date:
        # Split on explicit separators (em/en-dash, colon, pipe, or spaced hyphen)
        # without splitting inside ISO dates like "2026-11-02".
        parts = re.split(r"(?:\s+[-—–:|]\s+|\s*[—–:|]\s*)", cleaned, maxsplit=1)
        if len(parts) == 2:
            left, right = parts[0].strip(), parts[1].strip()
            if extract_date_from_text(left) == extracted_date and right:
                return right
            if extract_date_from_text(right) == extracted_date and left:
                return left
        # If the entire heading is just the date itself (e.g. "2026-11-02" or "Nobyembre 4, 2026")
        if cleaned == extracted_date or len(cleaned) <= 22:
            return None
    return cleaned


def _build_entry(
    *,
    raw_text: str,
    entry_date: str | None,
    date_source: str,
    title: str | None,
    source_filename: str,
    source_format: str,
) -> ParsedEntry | None:
    raw_stripped = raw_text.strip()
    if not raw_stripped:
        return None
    normalized = normalize_taglish_text(raw_stripped)
    if not normalized:
        return None
    return ParsedEntry(
        entry_date=entry_date,
        entry_month=month_from_date(entry_date),
        date_source=date_source,
        title=title.strip() if title and title.strip() else None,
        raw_text=raw_stripped,
        normalized_text=normalized,
        word_count=count_words(normalized),
        source_filename=source_filename,
        source_format=source_format,
        content_hash=compute_content_hash(entry_date, normalized),
    )


def parse_markdown(text: str, filename: str) -> IngestBatch:
    """Parse a Markdown (.md) journal file into dated or undated entries."""
    batch = IngestBatch(source_filename=filename, source_format="md")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    sections: list[tuple[str | None, str, str | None, list[str]]] = []
    current_date: str | None = None
    current_source: str = "missing"
    current_title: str | None = None
    current_lines: list[str] = []
    saw_dated_heading = False

    for line in lines:
        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            heading_text = heading_match.group(1).strip()
            heading_date = extract_date_from_text(heading_text)
            if heading_date:
                if saw_dated_heading or "".join(current_lines).strip():
                    if saw_dated_heading:
                        sections.append(
                            (current_date, current_source, current_title, current_lines)
                        )
                saw_dated_heading = True
                current_date = heading_date
                current_source = "explicit"
                current_title = _extract_title_from_heading(heading_text, heading_date)
                current_lines = []
                continue
            elif not saw_dated_heading and current_title is None:
                # Document-level title before first dated entry (e.g. "# November 2026 Journal")
                current_title = heading_text
                continue

        if _HR_RE.match(line):
            if saw_dated_heading and "".join(current_lines).strip():
                sections.append(
                    (current_date, current_source, current_title, current_lines)
                )
                current_date = None
                current_source = "missing"
                current_title = None
                current_lines = []
                saw_dated_heading = False
            continue

        current_lines.append(line)

    if saw_dated_heading and "".join(current_lines).strip():
        sections.append((current_date, current_source, current_title, current_lines))

    # Fallback: if no dated headings were found, split on '---' or treat whole file as one entry
    if not sections:
        raw_blocks = re.split(r"\n\s*(?:[-*_]{3,}|={3,})\s*\n", text.replace("\r\n", "\n"))
        filename_date = extract_date_from_filename(filename)
        for idx, block in enumerate(raw_blocks, start=1):
            block_stripped = block.strip()
            if not block_stripped:
                continue
            block_lines = block_stripped.split("\n")
            first_line = block_lines[0].strip()
            heading_m = _MD_HEADING_RE.match(first_line)
            title: str | None = None
            body_lines = block_lines
            if heading_m:
                title = heading_m.group(1).strip()
                body_lines = block_lines[1:]
            body_text = "\n".join(body_lines).strip() or block_stripped
            inline_date = extract_date_from_text(first_line)
            if inline_date:
                entry_date, date_source = inline_date, "explicit"
            elif filename_date:
                entry_date, date_source = filename_date, "filename"
            else:
                entry_date, date_source = None, "missing"
                batch.warnings.append(
                    f"{filename} (section {idx}): No date found; stored as undated."
                )
            entry = _build_entry(
                raw_text=body_text,
                entry_date=entry_date,
                date_source=date_source,
                title=title,
                source_filename=filename,
                source_format="md",
            )
            if entry:
                batch.entries.append(entry)
        return batch

    for sec_date, sec_source, sec_title, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        if sec_date is None:
            fn_date = extract_date_from_filename(filename)
            if fn_date:
                sec_date, sec_source = fn_date, "filename"
            else:
                batch.warnings.append(
                    f"{filename}: Entry '{sec_title or 'untitled'}' has no date; stored as undated."
                )
        entry = _build_entry(
            raw_text=body,
            entry_date=sec_date,
            date_source=sec_source,
            title=sec_title,
            source_filename=filename,
            source_format="md",
        )
        if entry:
            batch.entries.append(entry)

    return batch


def _is_txt_date_header(line: str) -> tuple[str | None, str | None]:
    """Detect whether a plain-text line is a standalone date header (not a long narrative sentence)."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return None, None
    # Strip optional leading "Date:" / "[" wrapper
    m = _TXT_DATE_PREFIX_RE.match(stripped)
    candidate = m.group(1) if m else stripped
    found_date = extract_date_from_text(candidate)
    if not found_date:
        return None, None
    # Avoid splitting on normal sentences that mention a date in passing:
    # A date header should be relatively short or start with Date:/a date token.
    starts_with_date_hint = bool(
        re.match(
            r"^(?:date\s*[:\-]|entry\s*[:\-]|\[|\d{1,4}[-/]|[A-Za-z]{3,12}\.?\s+\d{1,2})",
            stripped,
            re.IGNORECASE,
        )
    )
    if not starts_with_date_hint:
        return None, None
    title = _extract_title_from_heading(candidate, found_date)
    return found_date, title


def parse_txt(text: str, filename: str) -> IngestBatch:
    """Parse a plain text (.txt) journal file into dated or undated entries."""
    batch = IngestBatch(source_filename=filename, source_format="txt")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    sections: list[tuple[str | None, str, str | None, list[str]]] = []
    current_date: str | None = None
    current_source: str = "missing"
    current_title: str | None = None
    current_lines: list[str] = []
    saw_header = False

    for line in lines:
        if _HR_RE.match(line):
            if "".join(current_lines).strip():
                sections.append(
                    (current_date, current_source, current_title, current_lines)
                )
                current_date = None
                current_source = "missing"
                current_title = None
                current_lines = []
            continue

        hdr_date, hdr_title = _is_txt_date_header(line)
        if hdr_date:
            if "".join(current_lines).strip():
                sections.append(
                    (current_date, current_source, current_title, current_lines)
                )
            saw_header = True
            current_date = hdr_date
            current_source = "explicit"
            current_title = hdr_title
            current_lines = []
            continue

        current_lines.append(line)

    if "".join(current_lines).strip():
        sections.append((current_date, current_source, current_title, current_lines))

    filename_date = extract_date_from_filename(filename)

    if not saw_header and len(sections) == 1:
        sec_date, sec_source, sec_title, sec_lines = sections[0]
        body = "\n".join(sec_lines).strip()
        if filename_date:
            sec_date, sec_source = filename_date, "filename"
        else:
            sec_date, sec_source = None, "missing"
            batch.warnings.append(
                f"{filename}: No date header or filename date found; stored as undated."
            )
        entry = _build_entry(
            raw_text=body,
            entry_date=sec_date,
            date_source=sec_source,
            title=sec_title,
            source_filename=filename,
            source_format="txt",
        )
        if entry:
            batch.entries.append(entry)
        return batch

    for idx, (sec_date, sec_source, sec_title, sec_lines) in enumerate(sections, start=1):
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        if sec_date is None:
            if filename_date:
                sec_date, sec_source = filename_date, "filename"
            else:
                batch.warnings.append(
                    f"{filename} (section {idx}): Missing date; stored as undated."
                )
        entry = _build_entry(
            raw_text=body,
            entry_date=sec_date,
            date_source=sec_source,
            title=sec_title,
            source_filename=filename,
            source_format="txt",
        )
        if entry:
            batch.entries.append(entry)

    return batch


def _find_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames if name}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    # Substring fallback
    for norm_name, orig_name in lower_map.items():
        if any(cand in norm_name for cand in candidates):
            return orig_name
    return None


def parse_csv(text: str, filename: str) -> IngestBatch:
    """Parse a CSV (.csv) journal file with flexible column detection."""
    batch = IngestBatch(source_filename=filename, source_format="csv")
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if not reader.fieldnames:
        batch.warnings.append(f"{filename}: Empty CSV or missing header row.")
        return batch

    date_col = _find_column(list(reader.fieldnames), _CSV_DATE_CANDIDATES)
    text_col = _find_column(list(reader.fieldnames), _CSV_TEXT_CANDIDATES)
    title_col = _find_column(list(reader.fieldnames), _CSV_TITLE_CANDIDATES)

    if not text_col:
        batch.warnings.append(
            f"{filename}: Could not locate a journal text column "
            f"(expected one of {', '.join(_CSV_TEXT_CANDIDATES[:5])})."
        )
        return batch

    filename_date = extract_date_from_filename(filename)

    for row_idx, row in enumerate(reader, start=2):
        raw_text = (row.get(text_col) or "").strip()
        if not raw_text:
            continue
        title = (row.get(title_col) or "").strip() if title_col else None
        raw_date = (row.get(date_col) or "").strip() if date_col else ""
        parsed_date = extract_date_from_text(raw_date) if raw_date else None

        if parsed_date:
            entry_date, date_source = parsed_date, "explicit"
        elif filename_date:
            entry_date, date_source = filename_date, "filename"
        else:
            entry_date, date_source = None, "missing"
            batch.warnings.append(
                f"{filename} (row {row_idx}): Missing or unparseable date '{raw_date}'; stored as undated."
            )

        entry = _build_entry(
            raw_text=raw_text,
            entry_date=entry_date,
            date_source=date_source,
            title=title,
            source_filename=filename,
            source_format="csv",
        )
        if entry:
            batch.entries.append(entry)

    return batch


def parse_bytes(content: bytes, filename: str) -> IngestBatch:
    """Parse raw uploaded bytes based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{filename}'. "
            "Supported formats: .md, .txt, .csv"
        )
    text = _decode_bytes(content)
    if ext in {".md", ".markdown"}:
        return parse_markdown(text, filename)
    if ext == ".txt":
        return parse_txt(text, filename)
    return parse_csv(text, filename)


def parse_file(path: str | Path) -> IngestBatch:
    """Parse a local journal file from disk."""
    file_path = Path(path)
    return parse_bytes(file_path.read_bytes(), file_path.name)
