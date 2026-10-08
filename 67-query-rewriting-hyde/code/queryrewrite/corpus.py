"""Authored documentation fixture, labeled cases, and mock rewriter outputs."""

from __future__ import annotations

from .evaluation import LabeledCase
from .llm import MockEntry
from .types import Document

DOCUMENTS: tuple[Document, ...] = (
    Document(
        doc_id="abort-upload",
        title="Abort multipart uploads on failure",
        symbol="AbortMultipartOnFail",
        body=(
            "AbortMultipartOnFail aborts an in-flight S3 multipart upload and "
            "decrements the per-bucket retry budget when the upload fails. The "
            "abort call releases the uploaded parts and records the failure in "
            "the audit log."
        ),
    ),
    Document(
        doc_id="retry-budget",
        title="Per-bucket retry budget",
        symbol="RetryBudget",
        body=(
            "Each bucket has a retry budget. A failed upload decrements the budget "
            "once. When the budget is exhausted, new multipart uploads are rejected "
            "with 429 until the rolling window resets. Operators can raise the "
            "budget per bucket."
        ),
    ),
    Document(
        doc_id="presign-ttl",
        title="Presigned URL expiration",
        symbol="PresignUrl",
        body=(
            "Presigned upload URLs expire after fifteen minutes. An expired URL "
            "returns 403 and the client must request a new signature. Clock skew "
            "between client and server can expire URLs early."
        ),
    ),
    Document(
        doc_id="large-files",
        title="Multipart upload for large files",
        body=(
            "Files above 64 MiB use multipart upload. Each part is at least 8 MiB "
            "and at most 10,000 parts are allowed. Resume an interrupted multipart "
            "upload by listing parts and sending only missing ranges."
        ),
    ),
    Document(
        doc_id="cancelled-jobs",
        title="Cancelling background jobs",
        body=(
            "Cancelling a background job stops the worker at the next checkpoint. "
            "Cancelled jobs release their lease and do not consume the retry budget. "
            "A cancelled upload is not a failed upload."
        ),
    ),
    Document(
        doc_id="failure-playbook",
        title="Upload failure playbook",
        body=(
            "When an upload fails, check the client logs, retry once with backoff, "
            "and inspect the failure dashboard. Escalate repeated failures to the "
            "storage on-call. The playbook covers network timeouts, checksum "
            "mismatches, and credential errors."
        ),
    ),
    Document(
        doc_id="quota",
        title="Bucket storage quota",
        symbol="BucketQuota",
        body=(
            "A bucket quota caps total stored bytes. Quota is checked before an "
            "upload starts. Exceeding the quota returns 507 and does not decrement "
            "the retry budget."
        ),
    ),
    Document(
        doc_id="lifecycle-expiry",
        title="Object lifecycle expiration",
        symbol="LifecycleRule",
        body=(
            "Lifecycle rules delete aged stored objects automatically. A rule selects "
            "objects by prefix and age, then moves them to cold storage or removes "
            "them after thirty days. Lifecycle evaluation runs once per day."
        ),
    ),
    Document(
        doc_id="audit-retention",
        title="Audit event retention",
        body=(
            "Upload audit events are retained for ninety days in the compliance log. "
            "Security teams can export audit events to cold storage for a longer "
            "retention period. Audit records include the upload id and the acting "
            "principal."
        ),
    ),
    Document(
        doc_id="sse-kms",
        title="Server-side encryption with KMS",
        symbol="SseKms",
        body=(
            "Buckets encrypt objects with SSE-KMS by default. Each bucket replica "
            "uses the same customer-managed key. Encryption is applied after upload "
            "and before replication."
        ),
    ),
    Document(
        doc_id="replication",
        title="Cross-region bucket replication",
        symbol="ReplicationRule",
        body=(
            "Bucket replicas copy new objects to a second region within fifteen "
            "minutes. Replication is asynchronous and encrypted in transit. Failed "
            "replicas retry independently of the upload retry budget."
        ),
    ),
    Document(
        doc_id="checksum",
        title="Checksum mismatch on upload",
        body=(
            "A checksum mismatch fails the upload with 400. The client should re-read "
            "the file and retry with a new checksum. Repeated mismatches usually "
            "indicate a corrupted local cache."
        ),
    ),
    Document(
        doc_id="kms-rotation",
        title="KMS key rotation",
        symbol="KeyRotation",
        body=(
            "Customer-managed keys rotate every ninety days. Rotation re-wraps data "
            "keys without rewriting objects. Old key versions remain available for "
            "decryption."
        ),
    ),
    Document(
        doc_id="dashboard",
        title="Failure dashboard metrics",
        body=(
            "The failure dashboard charts upload errors, retry budget consumption, "
            "and abort counts per bucket. Alerts fire when the error rate exceeds "
            "two percent over five minutes."
        ),
    ),
)

PHRASING_QUERY = "what does our team do when uploads fail and the budget is gone?"
PARAPHRASE_QUERY = (
    "how do we clear out retired files after they sit around for a long time?"
)
MULTI_TOPIC_QUERY = (
    "how long are upload audit events kept and what key protects bucket replicas "
    "in the second region?"
)
ATOMIC_QUERY = "what does PresignUrl return when the signature expires?"

CASES: tuple[LabeledCase, ...] = (
    LabeledCase(
        case_id="phrasing-mismatch",
        query=PHRASING_QUERY,
        gold=("abort-upload",),
        category="phrasing",
    ),
    LabeledCase(
        case_id="paraphrase-variance",
        query=PARAPHRASE_QUERY,
        gold=("lifecycle-expiry",),
        category="paraphrase",
    ),
    LabeledCase(
        case_id="multi-topic",
        query=MULTI_TOPIC_QUERY,
        gold=("audit-retention", "sse-kms"),
        category="multi-topic",
    ),
    LabeledCase(
        case_id="atomic-identifier",
        query=ATOMIC_QUERY,
        gold=("presign-ttl",),
        category="atomic",
    ),
)

MOCK_OUTPUTS: dict[str, MockEntry] = {
    PHRASING_QUERY: MockEntry(
        hypothetical=(
            "AbortMultipartOnFail aborts an in-flight S3 multipart upload and "
            "decrements the per-bucket retry budget when the upload fails. The "
            "abort releases the uploaded parts and records the failure in the audit "
            "log."
        ),
        paraphrases=(
            "what happens when a background job is cancelled?",
            "how is the retry allowance tracked?",
            "which team owns storage quota errors?",
        ),
        subquestions=(PHRASING_QUERY,),
    ),
    PARAPHRASE_QUERY: MockEntry(
        hypothetical=(
            "Teams clear retired files by reviewing bucket storage usage and "
            "enforcing the storage quota. A scheduled cleanup process reports "
            "reclaimed bytes and storage growth to the operator."
        ),
        paraphrases=(
            "how does object lifecycle expiration delete aged stored objects "
            "automatically?",
            "when do lifecycle rules remove old objects?",
            "how is automated deletion of expired S3 objects configured?",
        ),
        subquestions=(PARAPHRASE_QUERY,),
    ),
    MULTI_TOPIC_QUERY: MockEntry(
        hypothetical=(
            "Upload audit events are retained for ninety days in the compliance "
            "log. Security teams can export the records to cold storage for a longer "
            "retention period."
        ),
        paraphrases=(
            "what is the retention period for upload audit events?",
            "where are compliance audit records exported?",
            "are bucket replicas in the second region encrypted?",
        ),
        subquestions=(
            "how long are upload audit events retained?",
            "what is the server-side encryption key for replicas?",
        ),
    ),
    ATOMIC_QUERY: MockEntry(
        hypothetical=(
            "Customer-managed KMS keys rotate every ninety days. An expired key "
            "version returns 403 until the object is re-encrypted."
        ),
        paraphrases=(
            "why does an expired presigned URL return 403?",
            "what happens when the upload signature times out?",
            "how long is a presigned upload URL valid?",
        ),
        subquestions=(ATOMIC_QUERY,),
    ),
}
