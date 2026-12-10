"""Journal ingestion package for .md, .txt, and .csv TagLish logs."""

from src.ingestion.date_parser import (
    extract_date_from_filename,
    extract_date_from_text,
    month_from_date,
)
from src.ingestion.hasher import compute_content_hash
from src.ingestion.models import IngestBatch, ParsedEntry
from src.ingestion.parsers import SUPPORTED_EXTENSIONS, parse_bytes, parse_file

__all__ = [
    "IngestBatch",
    "ParsedEntry",
    "SUPPORTED_EXTENSIONS",
    "compute_content_hash",
    "extract_date_from_filename",
    "extract_date_from_text",
    "month_from_date",
    "parse_bytes",
    "parse_file",
]
