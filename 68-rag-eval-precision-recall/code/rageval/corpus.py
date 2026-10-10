"""Authored 16-document corpus for the offline retrieval comparison."""

from __future__ import annotations

from dataclasses import dataclass

from .text import document_text


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    title: str
    symbol: str | None
    body: str

    def text(self) -> str:
        return document_text(self)


DOCUMENTS: tuple[Document, ...] = (
    Document(
        "abort-threshold",
        "Abort threshold for multipart uploads",
        "AbortMultipartOnFail",
        "An upload is cancelled automatically after three failed parts. "
        "The threshold counts consecutive failed parts, not retries. "
        "A successful retry resets the counter to zero.",
    ),
    Document(
        "abort-manual",
        "Abort a multipart upload manually",
        "AbortMultipartUpload",
        "Call the abort operation to cancel an in-flight transfer immediately. "
        "The request removes incomplete parts and releases storage. "
        "Manual cancellation does not wait for the failure threshold.",
    ),
    Document(
        "presign-ttl",
        "Presigned URL lifetime",
        "PRESIGN_TTL_SECONDS",
        "A signed link expires after 900 seconds. An expired signature returns "
        "HTTP 403. Regenerate the link before the deadline. Extending the "
        "lifetime requires a policy change.",
    ),
    Document(
        "presign-cache",
        "Cache presigned URLs",
        None,
        "Cache a presigned URL lifetime only until its signature expires. "
        "Caching does not extend the presigned URL lifetime. A cached URL that "
        "has expired still returns 403.",
    ),
    Document(
        "part-size",
        "Multipart part size limits",
        "MIN_PART_SIZE",
        "Choose a size between 8 MiB and 5 GiB. Pieces smaller than 8 MiB are "
        "rejected, except the final piece. Size determines upload parallelism "
        "and retry cost.",
    ),
    Document(
        "resume",
        "Resume an interrupted upload",
        "ResumeUploadFromPart",
        "The resume operation restarts a stalled transfer at the last "
        "acknowledged part. The client sends the part number and upload id. "
        "It avoids resending completed parts.",
    ),
    Document(
        "checksum",
        "Per-part checksum algorithm",
        "PART_CHECKSUM_ALGORITHM",
        "Send a SHA-256 digest with every part. The service rejects a part when "
        "its digest does not match. Digests are validated per part, not for the "
        "assembled object.",
    ),
    Document(
        "quota",
        "Tenant storage quota",
        "TENANT_QUOTA_BYTES",
        "Each tenant has a 10 TiB allowance. New uploads fail with 507 when the "
        "allowance is exhausted. Deleting objects frees allowance after garbage "
        "collection.",
    ),
    Document(
        "iam",
        "403 from a missing IAM permission",
        "s3:PutObject",
        "A 403 response can come from a missing put permission, not only from "
        "an expired link. Check the policy before rotating credentials. Policy "
        "changes propagate within minutes.",
    ),
    Document(
        "lifecycle",
        "Lifecycle expiration rules",
        None,
        "Rules move objects to cold storage after 30 days and delete them after "
        "365 days. The clock starts at object creation. Incomplete multipart "
        "uploads are removed after seven days.",
    ),
    Document(
        "concurrency",
        "Concurrent part uploads",
        "MAX_PART_CONCURRENCY",
        "Limit concurrent parts to four per transfer. Higher concurrency "
        "increases throughput but also increases throttling risk. Retry "
        "throttled parts with exponential backoff.",
    ),
    Document(
        "copy",
        "Copy large objects",
        "COPY_PART_SIZE",
        "The copy call can copy up to 5 GiB in one request. Larger objects "
        "require a multipart copy. The copy preserves the source digest unless "
        "metadata is replaced.",
    ),
    Document(
        "versioning",
        "Object versioning",
        "VERSIONING_ENABLED",
        "Every overwrite becomes a new object version. Delete markers hide an "
        "object without removing its versions. Rules can expire noncurrent "
        "versions.",
    ),
    Document(
        "encryption",
        "Server-side encryption",
        "SSE_ALGORITHM",
        "Encryption uses AES-256 by default. Supply a KMS key to use SSE-KMS. "
        "Encryption does not change the signed link lifetime.",
    ),
    Document(
        "throttle",
        "Throttling during uploads",
        "RETRY_AFTER_SECONDS",
        "The service returns 429 when a transfer exceeds its request rate. "
        "Retry the request after the delay in the response header. Persistent "
        "throttling needs a lower concurrency.",
    ),
    Document(
        "audit",
        "Upload audit events",
        None,
        "Every completed transfer emits an event with the object key and part "
        "count. Failed parts emit a separate event. Events are retained for 90 "
        "days.",
    ),
)
