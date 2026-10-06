"""Authored fixture corpus, training groups, and held-out query suite."""

from __future__ import annotations

from dataclasses import dataclass

from .evaluation import LabeledQuery
from .types import Document, TrainingTriple

DOCUMENTS: tuple[Document, ...] = (
    Document(
        doc_id="abort-upload",
        title="Abort an in-flight multipart upload",
        symbol="AbortMultipartOnFail",
        body=(
            "Cancel a multipart upload when a part fails. The failed part marks "
            "the upload cancelled and releases its presigned part URLs."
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
        doc_id="abort-legacy",
        title="AbortMultipartOnFail migration notes",
        body=(
            "AbortMultipartOnFail is the legacy helper. It remains for two more "
            "releases, then the SDK removes it. Owners should update runbooks "
            "and dashboards before the cutoff."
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
        doc_id="resume-ui",
        title="Resume upload in the console",
        body=(
            "The console shows a Continue button after a page reload. The button "
            "restarts the browser view, not the transfer; it does not recover "
            "the last acknowledged part."
        ),
    ),
    Document(
        doc_id="large-files",
        title="Uploading large files",
        body=(
            "Split large uploads into parts, cap part concurrency, and retry "
            "throttled parts. Upload throughput depends on part size. "
            "Interrupted transfers can resume or abort."
        ),
    ),
    Document(
        doc_id="presign-ttl",
        title="Presigned URL lifetime",
        symbol="PRESIGN_TTL_SECONDS",
        body=(
            "Presigned URLs expire after PRESIGN_TTL_SECONDS. An expired URL "
            "returns 403 and must be regenerated. Temporary links stop working "
            "when the signature expires."
        ),
    ),
    Document(
        doc_id="presign-cache",
        title="Cache presigned upload URLs",
        body=(
            "Cache signed upload URLs for reuse while they remain valid. Do not "
            "cache a URL after the signature expires. Caching does not extend "
            "PRESIGN_TTL_SECONDS."
        ),
    ),
    Document(
        doc_id="auth-permissions",
        title="403 from missing IAM permission",
        body=(
            "A 403 response can mean the caller lacks s3:PutObject permission. "
            "IAM policy changes take effect quickly. This is unrelated to URL "
            "expiry."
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
        doc_id="quota-billing",
        title="Storage billing dashboard",
        body=(
            "The billing dashboard reports storage usage and monthly invoice "
            "totals. It does not enforce the upload quota and does not return 507."
        ),
    ),
    Document(
        doc_id="cleanup",
        title="Clean up abandoned uploads",
        body=(
            "Abandoned multipart uploads are garbage collected after seven days. "
            "Cleanup deletes uncommitted parts. Unfinished uploads consume quota "
            "until cleanup."
        ),
    ),
    Document(
        doc_id="cleanup-dashboard",
        title="Cleanup metrics dashboard",
        body=(
            "The cleanup dashboard charts deleted part counts and job durations. "
            "It reports past cleanup runs but does not schedule garbage collection."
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
        doc_id="retry-examples",
        title="Retry examples",
        body=(
            "Example clients retry throttled requests with a short sleep. The "
            "snippets show loop syntax, not the service retry policy or backoff "
            "ceiling."
        ),
    ),
    Document(
        doc_id="checksum",
        title="Checksum verification",
        body=(
            "Each uploaded part carries a SHA-256 checksum. Mismatched parts are "
            "rejected before commit. A failed checksum aborts the upload."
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
        doc_id="observability",
        title="Upload observability",
        body=(
            "Track upload counts, part failures, retry attempts, and completion "
            "latency in metrics and logs. Dashboards alert when the error rate "
            "rises."
        ),
    ),
    Document(
        doc_id="migration-note",
        title="Release checklist",
        body=(
            "The release checklist covers dashboards, alerts, runbooks, and the "
            "compatibility matrix. File a ticket if a service still imports the "
            "legacy client."
        ),
    ),
)

DOCUMENT_BY_ID: dict[str, Document] = {
    document.doc_id: document for document in DOCUMENTS
}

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
    LabeledQuery("space taken by unfinished uploads", "cleanup", "paraphrase"),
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

_DEMO_QUERY_TEXTS = frozenset(
    {
        "AbortMultipartOnFail",
        "pick up an interrupted transfer where it stopped",
        "why does an upload URL return 403",
    }
)

DEMO_QUERIES: tuple[LabeledQuery, ...] = tuple(
    labeled for labeled in LABELED_QUERIES if labeled.query in _DEMO_QUERY_TEXTS
)


@dataclass(frozen=True, slots=True)
class _TrainingGroup:
    query: str
    positive: str
    negatives: tuple[str, ...]


# Training queries are authored independently of the held-out LABELED_QUERIES.
# tests/test_corpus.py enforces that no evaluation query appears here and that
# no training query shares 45% or more of its tokens with an evaluation query.
_TRAINING_GROUPS: tuple[_TrainingGroup, ...] = (
    _TrainingGroup(
        "which helper cancels a multipart upload when one part fails",
        "abort-upload",
        ("failure-playbook", "abort-legacy", "large-files"),
    ),
    _TrainingGroup(
        "legacy AbortMultipartOnFail removal timeline",
        "abort-legacy",
        ("abort-upload", "migration-note"),
    ),
    _TrainingGroup(
        "continue a transfer from the last acknowledged part",
        "resume-upload",
        ("resume-ui", "large-files"),
    ),
    _TrainingGroup(
        "console continue button after reload",
        "resume-ui",
        ("resume-upload", "large-files"),
    ),
    _TrainingGroup(
        "presigned URL expiry seconds",
        "presign-ttl",
        ("presign-cache", "auth-permissions"),
    ),
    _TrainingGroup(
        "403 because the signature expired",
        "presign-ttl",
        ("auth-permissions", "quota", "presign-cache"),
    ),
    _TrainingGroup(
        "403 from missing IAM permission",
        "auth-permissions",
        ("presign-ttl", "quota"),
    ),
    _TrainingGroup(
        "storage reclaimed after seven days",
        "cleanup",
        ("cleanup-dashboard", "quota"),
    ),
    _TrainingGroup(
        "cleanup metrics job durations",
        "cleanup-dashboard",
        ("cleanup", "observability"),
    ),
    _TrainingGroup(
        "retry delay doubles up to a ceiling",
        "retry-policy",
        ("retry-examples", "webhooks"),
    ),
    _TrainingGroup(
        "retry example loop syntax",
        "retry-examples",
        ("retry-policy", "observability"),
    ),
    _TrainingGroup(
        "checksum mismatch before commit",
        "checksum",
        ("complete-upload", "retry-policy"),
    ),
    _TrainingGroup(
        "ordered part list commit",
        "complete-upload",
        ("multipart-limits", "checksum"),
    ),
    _TrainingGroup(
        "tenant storage limit 507",
        "quota",
        ("quota-billing", "cleanup"),
    ),
    _TrainingGroup(
        "billing invoice dashboard",
        "quota-billing",
        ("quota", "observability"),
    ),
    _TrainingGroup(
        "job cancelled before a worker starts",
        "cancel-queued",
        ("abort-upload", "retry-policy"),
    ),
    _TrainingGroup(
        "maximum parts and part size",
        "multipart-limits",
        ("large-files", "complete-upload"),
    ),
    _TrainingGroup(
        "webhook at-least-once delivery",
        "webhooks",
        ("retry-policy", "observability"),
    ),
    _TrainingGroup(
        "upload metrics and logs",
        "observability",
        ("webhooks", "cleanup-dashboard"),
    ),
    _TrainingGroup(
        "release runbook compatibility checklist",
        "migration-note",
        ("abort-legacy", "observability"),
    ),
    _TrainingGroup(
        "what does AbortMultipartOnFail do",
        "abort-upload",
        ("abort-legacy", "failure-playbook", "cancel-queued"),
    ),
    _TrainingGroup(
        "AbortMultipartOnFail API reference",
        "abort-upload",
        ("abort-legacy", "failure-playbook", "migration-note"),
    ),
    _TrainingGroup(
        "what does RetryBackoff control",
        "retry-policy",
        ("retry-examples", "webhooks", "cancel-queued"),
    ),
    _TrainingGroup(
        "what does CompleteMultipartUpload commit",
        "complete-upload",
        ("multipart-limits", "checksum", "cancel-queued"),
    ),
    _TrainingGroup(
        "what happens to a cancelled upload",
        "abort-upload",
        ("cancel-queued", "cleanup", "failure-playbook"),
    ),
    _TrainingGroup(
        "handle a cancelled upload",
        "abort-upload",
        ("cancel-queued", "cleanup", "resume-ui"),
    ),
    _TrainingGroup(
        "stop a multipart transfer after a part error",
        "abort-upload",
        ("failure-playbook", "multipart-limits", "cancel-queued"),
    ),
    _TrainingGroup(
        "resume after a transfer stalls",
        "resume-upload",
        ("resume-ui", "large-files", "cancel-queued"),
    ),
    _TrainingGroup(
        "resume an interrupted transfer",
        "resume-upload",
        ("resume-ui", "large-files", "cancel-queued"),
    ),
    _TrainingGroup(
        "restart an interrupted large upload",
        "resume-upload",
        ("resume-ui", "large-files", "abort-upload"),
    ),
    _TrainingGroup(
        "temporary link expired and stopped working",
        "presign-ttl",
        ("presign-cache", "auth-permissions", "cancel-queued"),
    ),
    _TrainingGroup(
        "temporary link stopped working after expiry",
        "presign-ttl",
        ("presign-cache", "auth-permissions", "cancel-queued"),
    ),
    _TrainingGroup(
        "expired signature returns forbidden",
        "presign-ttl",
        ("auth-permissions", "presign-cache", "cancel-queued"),
    ),
    _TrainingGroup(
        "missing permission returns forbidden",
        "auth-permissions",
        ("presign-ttl", "quota", "cancel-queued"),
    ),
    _TrainingGroup(
        "unfinished uploads consume storage",
        "cleanup",
        ("quota", "cleanup-dashboard", "cancel-queued"),
    ),
    _TrainingGroup(
        "remove parts left by abandoned uploads",
        "cleanup",
        ("cleanup-dashboard", "complete-upload", "cancel-queued"),
    ),
    _TrainingGroup(
        "abandoned uploads are deleted after seven days",
        "cleanup",
        ("quota-billing", "cleanup-dashboard", "cancel-queued"),
    ),
    _TrainingGroup(
        "storage quota returns 507",
        "quota",
        ("quota-billing", "cleanup", "cancel-queued"),
    ),
    _TrainingGroup(
        "billing invoice shows monthly total",
        "quota-billing",
        ("quota", "observability", "cancel-queued"),
    ),
    _TrainingGroup(
        "retry delay increases after each failure",
        "retry-policy",
        ("retry-examples", "webhooks", "cancel-queued"),
    ),
    _TrainingGroup(
        "retry backoff doubles the delay",
        "retry-policy",
        ("retry-examples", "webhooks", "cancel-queued"),
    ),
    _TrainingGroup(
        "part checksum mismatch",
        "checksum",
        ("complete-upload", "retry-policy", "cancel-queued"),
    ),
    _TrainingGroup(
        "commit ordered parts",
        "complete-upload",
        ("multipart-limits", "checksum", "cancel-queued"),
    ),
    _TrainingGroup(
        "ordered part list completion",
        "complete-upload",
        ("multipart-limits", "checksum", "cancel-queued"),
    ),
    _TrainingGroup(
        "queued job cancellation before worker",
        "cancel-queued",
        ("abort-upload", "retry-policy", "resume-ui"),
    ),
    _TrainingGroup(
        "maximum number of parts",
        "multipart-limits",
        ("large-files", "complete-upload", "cancel-queued"),
    ),
    _TrainingGroup(
        "part size limit",
        "multipart-limits",
        ("large-files", "complete-upload", "cancel-queued"),
    ),
    _TrainingGroup(
        "webhook delivery retries",
        "webhooks",
        ("retry-policy", "observability", "cancel-queued"),
    ),
    _TrainingGroup(
        "legacy client release checklist",
        "migration-note",
        ("abort-legacy", "observability", "cancel-queued"),
    ),
    _TrainingGroup(
        "cancelled upload handling",
        "abort-upload",
        ("cleanup", "cancel-queued", "failure-playbook"),
    ),
    _TrainingGroup(
        "what to do with a cancelled upload",
        "abort-upload",
        ("cleanup", "resume-ui", "cancel-queued"),
    ),
    _TrainingGroup(
        "failed part should cancel the upload",
        "abort-upload",
        ("failure-playbook", "retry-policy", "resume-upload"),
    ),
    _TrainingGroup(
        "cancelled upload after failure",
        "abort-upload",
        ("cleanup", "cancel-queued", "resume-ui"),
    ),
    _TrainingGroup(
        "abandoned uploads take up space",
        "cleanup",
        ("abort-upload", "quota", "presign-ttl"),
    ),
    _TrainingGroup(
        "unfinished uploads occupy storage space",
        "cleanup",
        ("quota", "abort-upload", "presign-ttl"),
    ),
    _TrainingGroup(
        "space consumed by incomplete uploads",
        "cleanup",
        ("quota", "large-files", "presign-ttl"),
    ),
    _TrainingGroup(
        "storage taken by abandoned parts",
        "cleanup",
        ("quota", "abort-upload", "presign-ttl"),
    ),
    _TrainingGroup(
        "resume a big upload after an interruption",
        "resume-upload",
        ("large-files", "abort-upload", "checksum"),
    ),
    _TrainingGroup(
        "restart a large upload after interruption",
        "resume-upload",
        ("large-files", "abort-upload", "multipart-limits"),
    ),
    _TrainingGroup(
        "upload URL returns 403 after expiry",
        "presign-ttl",
        ("webhooks", "auth-permissions", "abort-upload"),
    ),
    _TrainingGroup(
        "upload URL 403 expired signature",
        "presign-ttl",
        ("webhooks", "auth-permissions", "abort-upload"),
    ),
    _TrainingGroup(
        "a presigned upload URL returned 403",
        "presign-ttl",
        ("webhooks", "auth-permissions", "abort-upload"),
    ),
    _TrainingGroup(
        "upload URL forbidden after expiry",
        "presign-ttl",
        ("auth-permissions", "webhooks", "quota"),
    ),
)

TRAIN_QUERIES: tuple[str, ...] = tuple(
    group.query for group in _TRAINING_GROUPS
)


def _build_training_triples() -> tuple[TrainingTriple, ...]:
    triples: list[TrainingTriple] = []
    for group in _TRAINING_GROUPS:
        positive = DOCUMENT_BY_ID[group.positive]
        triples.append(
            TrainingTriple(group.query, positive.text(), 1.0)
        )
        for negative_id in group.negatives:
            negative = DOCUMENT_BY_ID[negative_id]
            triples.append(
                TrainingTriple(group.query, negative.text(), 0.0)
            )
    return tuple(triples)


TRAIN_TRIPLES: tuple[TrainingTriple, ...] = _build_training_triples()
