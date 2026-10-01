"""Chunk-length and boundary-failure diagnostics."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .corpus import Corpus
from .types import Chunk

_HEADING_ONLY_RE = re.compile(r"#{1,6}[ \t]+\S(?:[^\n]*\S)?")
_TOKEN_CHAR_RE = re.compile(r"[A-Za-z0-9_]")


@dataclass(frozen=True, slots=True)
class ChunkStats:
    count: int
    mean_chars: float
    median_chars: int
    p95_chars: int
    max_chars: int


@dataclass(frozen=True, slots=True)
class FailureReport:
    chunk_count: int
    fragment_starts: int
    fragment_ends: int
    mid_token_cuts: int
    header_only: int


@dataclass(frozen=True, slots=True)
class Diagnostics:
    stats: ChunkStats
    failures: FailureReport


def chunk_stats(chunks: Sequence[Chunk]) -> ChunkStats:
    """Length summary with a nearest-rank p95."""
    lengths = sorted(chunk.end - chunk.start for chunk in chunks)
    if not lengths:
        return ChunkStats(
            count=0,
            mean_chars=0.0,
            median_chars=0,
            p95_chars=0,
            max_chars=0,
        )
    count = len(lengths)
    p95_index = math.ceil(0.95 * count) - 1
    return ChunkStats(
        count=count,
        mean_chars=sum(lengths) / count,
        median_chars=lengths[count // 2],
        p95_chars=lengths[p95_index],
        max_chars=lengths[-1],
    )


def failure_report(text: str, chunks: Sequence[Chunk]) -> FailureReport:
    """Count proxy signals for orphan fragments, symbol cuts, and heading-only chunks."""
    fragment_starts = 0
    fragment_ends = 0
    mid_token_cuts = 0
    header_only = 0
    for chunk in chunks:
        start, end = chunk.start, chunk.end
        if start > 0 and text[start - 1] not in " \t\n.!?:;":
            fragment_starts += 1
        if end < len(text) and text[end] not in " \t\n.!?":
            fragment_ends += 1
        if (
            start > 0
            and _TOKEN_CHAR_RE.fullmatch(text[start - 1]) is not None
            and _TOKEN_CHAR_RE.fullmatch(text[start]) is not None
        ):
            mid_token_cuts += 1
        if (
            end < len(text)
            and _TOKEN_CHAR_RE.fullmatch(text[end - 1]) is not None
            and _TOKEN_CHAR_RE.fullmatch(text[end]) is not None
        ):
            mid_token_cuts += 1
        if _HEADING_ONLY_RE.fullmatch(chunk.text.strip()) is not None:
            header_only += 1
    return FailureReport(
        chunk_count=len(chunks),
        fragment_starts=fragment_starts,
        fragment_ends=fragment_ends,
        mid_token_cuts=mid_token_cuts,
        header_only=header_only,
    )


def merge_reports(reports: Iterable[FailureReport]) -> FailureReport:
    chunk_count = fragment_starts = fragment_ends = mid_token_cuts = header_only = 0
    for report in reports:
        chunk_count += report.chunk_count
        fragment_starts += report.fragment_starts
        fragment_ends += report.fragment_ends
        mid_token_cuts += report.mid_token_cuts
        header_only += report.header_only
    return FailureReport(
        chunk_count=chunk_count,
        fragment_starts=fragment_starts,
        fragment_ends=fragment_ends,
        mid_token_cuts=mid_token_cuts,
        header_only=header_only,
    )


def analyze(
    corpus: Corpus, chunks_by_doc: Mapping[str, Sequence[Chunk]]
) -> Diagnostics:
    """Aggregate chunk lengths and failure counts over every document in a corpus."""
    all_chunks: list[Chunk] = []
    reports: list[FailureReport] = []
    for document in corpus.documents:
        chunks = chunks_by_doc.get(document.doc_id, ())
        all_chunks.extend(chunks)
        reports.append(failure_report(document.text, chunks))
    return Diagnostics(
        stats=chunk_stats(all_chunks),
        failures=merge_reports(reports),
    )
