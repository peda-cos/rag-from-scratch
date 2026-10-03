"""Authored documentation fixture and labeled query suite."""

from __future__ import annotations

from .evaluation import LabeledQuery
from .types import Document

DOCUMENTS: tuple[Document, ...] = (
    Document(
        doc_id="abort-upload",
        title="Abort an in-flight multipart upload",
        symbol="AbortMultipartOnFail",
        body=(
            "Cancel multipart uploads when a part fails. A failed part marks the "
            "upload cancelled and releases its presigned part URLs."
        ),
    ),
    Document(
        doc_id="resume-upload",
        title="Resume an interrupted upload",
        symbol="ResumeUploadFromPart",
        body=(
            "Restart a stalled transfer from the last acknowledged part. "
            "Resuming avoids re-sending completed parts."
        ),
    ),
    Document(
        doc_id="large-files",
        title="Uploading large files",
        body=(
            "Split large uploads into parts, cap part concurrency, and retry "
            "throttled parts. Upload throughput depends on part size. Uploads "
            "that fail part way can be resumed or cancelled."
        ),
    ),
    Document(
        doc_id="presign-ttl",
        title="Presigned URL lifetime",
        symbol="PRESIGN_TTL_SECONDS",
        body=(
            "Presigned URLs expire after PRESIGN_TTL_SECONDS. Expired URLs "
            "return 403 and must be regenerated. Temporary links stop working "
            "when the signature expires."
        ),
    ),
    Document(
        doc_id="cleanup",
        title="Clean up abandoned uploads",
        body=(
            "Abandoned multipart uploads are garbage collected after seven days. "
            "Cleanup deletes uncommitted parts. Unfinished uploads consume "
            "storage quota until cleanup."
        ),
    ),
    Document(
        doc_id="retry-policy",
        title="Retry policy",
        symbol="RetryBackoff",
        body=(
            "RetryBackoff doubles the delay after each failed request up to a "
            "ceiling. Failed parts are retried with jitter, then the upload aborts."
        ),
    ),
    Document(
        doc_id="checksum",
        title="Checksum verification",
        body=(
            "Each uploaded part carries a SHA-256 checksum. Mismatched parts are "
            "rejected before commit. Failed checksum verification aborts the upload."
        ),
    ),
    Document(
        doc_id="quota",
        title="Per-tenant upload quota",
        body=(
            "Tenants may store ten terabytes. Exceeding the quota fails new "
            "uploads with 507. Quota is checked when an upload starts."
        ),
    ),
    Document(
        doc_id="complete-upload",
        title="Complete a multipart upload",
        symbol="CompleteMultipartUpload",
        body=(
            "Commits the ordered part list and returns the final object key. "
            "Completion requires every part checksum and at least one part."
        ),
    ),
    Document(
        doc_id="cancel-queued",
        title="Cancel a queued processing job",
        symbol="CancelQueuedJob",
        body=(
            "Cancellation stops a queued job before a worker picks it up. "
            "Running jobs ignore cancellation requests. This is unrelated to "
            "multipart uploads."
        ),
    ),
    Document(
        doc_id="multipart-limits",
        title="Multipart upload limits",
        body=(
            "Up to 10,000 parts per multipart upload, each part at most 5 GiB. "
            "Part numbers must be consecutive. A failed part aborts the "
            "multipart upload."
        ),
    ),
    Document(
        doc_id="webhooks",
        title="Upload event webhooks",
        body=(
            "Upload completion and failure events are delivered to registered "
            "webhooks with at-least-once semantics. Delivery retries use "
            "exponential backoff."
        ),
    ),
    Document(
        doc_id="failure-playbook",
        title="Upload failure playbook",
        body=(
            "When a multipart upload fails, abort the multipart upload. Abort "
            "multipart uploads after a failed part. Abort multipart on fail. "
            "This playbook covers abort multipart on fail."
        ),
    ),
    Document(
        doc_id="migration-note",
        title="AbortMultipartOnFail migration notes",
        body=(
            "AbortMultipartOnFail is the old helper. AbortMultipartOnFail is "
            "the old helper. See the release checklist and the compatibility "
            "matrix. File a ticket if your service still imports the legacy "
            "client. The legacy client remains available for two more releases, "
            "after which it is removed from the SDK. Owners should update "
            "dashboards, alerts, and runbooks before the cutoff. Support "
            "responds within one business day."
        ),
    ),
)

DEMO_QUERIES: tuple[LabeledQuery, ...] = (
    LabeledQuery("AbortMultipartOnFail", "abort-upload", "literal"),
    LabeledQuery(
        "how do we handle cancelled uploads", "abort-upload", "paraphrase"
    ),
    LabeledQuery(
        "why does an upload URL return 403", "presign-ttl", "ambiguous"
    ),
)

LABELED_QUERIES: tuple[LabeledQuery, ...] = (
    LabeledQuery("AbortMultipartOnFail", "abort-upload", "literal"),
    LabeledQuery("PRESIGN_TTL_SECONDS", "presign-ttl", "literal"),
    LabeledQuery("RetryBackoff", "retry-policy", "literal"),
    LabeledQuery("CompleteMultipartUpload", "complete-upload", "literal"),
    LabeledQuery(
        "how do we handle cancelled uploads", "abort-upload", "paraphrase"
    ),
    LabeledQuery(
        "pick up an interrupted transfer where it stopped",
        "resume-upload",
        "paraphrase",
    ),
    LabeledQuery("temporary links that stop working", "presign-ttl", "paraphrase"),
    LabeledQuery(
        "space taken by unfinished uploads", "cleanup", "paraphrase"
    ),
    LabeledQuery(
        "cancel multipart upload after a failed part", "abort-upload", "ambiguous"
    ),
    LabeledQuery(
        "resume a large upload that was interrupted",
        "resume-upload",
        "ambiguous",
    ),
    LabeledQuery(
        "why does an upload URL return 403", "presign-ttl", "ambiguous"
    ),
    LabeledQuery(
        "delete parts from abandoned uploads", "cleanup", "ambiguous"
    ),
)
