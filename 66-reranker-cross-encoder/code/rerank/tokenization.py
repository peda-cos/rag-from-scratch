"""Deterministic packing of a query and a document into one id sequence."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
RESERVED_IDS = 3

IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# A full stemmer is unnecessary for a fixture; these common forms otherwise
# split one concept into unrelated hashed tokens (cancel/cancelled, etc.).
_STEM_EXCEPTIONS = {
    "abandoned": "abandon",
    "cancellation": "cancel",
    "cancelled": "cancel",
    "cancelling": "cancel",
    "completed": "complete",
    "completion": "complete",
    "deleted": "delete",
    "deleting": "delete",
    "expired": "expire",
    "expires": "expire",
    "expiring": "expire",
    "expiry": "expire",
    "failed": "fail",
    "fails": "fail",
    "resumed": "resume",
    "resumes": "resume",
    "resuming": "resume",
    "uploaded": "upload",
    "uploading": "upload",
    "uploads": "upload",
}


def stem_token(token: str) -> str:
    """Normalize common English suffixes to one deterministic surface form."""
    special = _STEM_EXCEPTIONS.get(token)
    if special is not None:
        return special
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    if (
        len(token) > 3
        and token[-1] == token[-2]
        and token[-1] not in "aeiou"
    ):
        token = token[:-1]
    return token


@dataclass(frozen=True, slots=True)
class PackedPair:
    """One query/document pair as ids plus segment ids."""

    ids: tuple[int, ...]
    type_ids: tuple[int, ...]


def split_parts(token: str) -> list[str]:
    """Split camelCase, snake_case, dot, and dash runs into lowercase parts."""
    spaced = CAMEL_BOUNDARY.sub(" ", token)
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", spaced) if part]


def content_tokens(text: str) -> list[str]:
    """Return the compound token and its subword parts for every match.

    Keeping both shapes matters: the compound carries exact identifier
    evidence, while the parts let a paraphrased query meet the same document.
    """
    tokens: list[str] = []
    for match in IDENT_RE.findall(text):
        parts = split_parts(match)
        if len(parts) > 1:
            tokens.append(match.lower())
            tokens.extend(stem_token(part) for part in parts)
        else:
            tokens.append(stem_token(parts[0]))
    return tokens


def token_id(token: str, vocab_size: int = 1024) -> int:
    """Hash a token into the learned embedding table without a vocabulary."""
    if vocab_size <= RESERVED_IDS:
        raise ValueError("vocab_size must be greater than 3")
    digest = hashlib.blake2b(
        token.encode("utf-8"),
        digest_size=8,
        person=b"rerank66",
    ).digest()
    return RESERVED_IDS + int.from_bytes(digest, "big") % (vocab_size - RESERVED_IDS)


def tokenize_pair(
    query: str,
    document: str,
    *,
    vocab_size: int = 1024,
    max_length: int = 64,
) -> PackedPair:
    """Pack ``[CLS] query [SEP] document [SEP]`` with segment ids.

    The document is truncated before the query so a long passage cannot crowd
    out the query signal.  When both sides have content, one document token is
    reserved so extreme truncation still produces a pair the model can score;
    at least two content slots are required in that case.
    The three special tokens are always preserved.
    """
    if vocab_size <= RESERVED_IDS:
        raise ValueError("vocab_size must be greater than 3")
    if max_length < 3:
        raise ValueError("max_length must be at least 3")

    query_tokens = content_tokens(query)
    document_tokens = content_tokens(document)
    available = max_length - 3
    if query_tokens and document_tokens and available < 2:
        raise ValueError(
            "max_length is too small to pack query and document content"
        )
    query_limit = available
    if query_tokens and document_tokens and available >= 2:
        query_limit = available - 1
    query_length = min(len(query_tokens), query_limit)
    document_length = min(len(document_tokens), available - query_length)

    ids = [CLS_ID]
    ids.extend(token_id(token, vocab_size) for token in query_tokens[:query_length])
    ids.append(SEP_ID)
    ids.extend(
        token_id(token, vocab_size) for token in document_tokens[:document_length]
    )
    ids.append(SEP_ID)
    type_ids = [0] * (query_length + 2) + [1] * (document_length + 1)
    return PackedPair(ids=tuple(ids), type_ids=tuple(type_ids))
