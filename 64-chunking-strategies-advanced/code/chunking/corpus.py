"""Small authored corpora with exact, needle-derived gold answer spans."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    doc_id: str
    text: str
    gold_start: int
    gold_end: int


@dataclass(frozen=True, slots=True)
class Corpus:
    name: str
    documents: tuple[Document, ...]
    queries: tuple[Query, ...]


def _document(doc_id: str, title: str, paragraphs: list[str]) -> Document:
    return Document(doc_id=doc_id, title=title, text="\n\n".join(paragraphs))


def _markdown_document(doc_id: str, title: str, body: str) -> Document:
    return Document(
        doc_id=doc_id,
        title=title,
        text=textwrap.dedent(body).strip(),
    )


def _query(document: Document, query_id: str, question: str, needle: str) -> Query:
    occurrences = document.text.count(needle)
    if occurrences != 1:
        raise ValueError(
            f"needle for {query_id!r} must occur exactly once in "
            f"{document.doc_id!r}, found {occurrences}"
        )
    start = document.text.index(needle)
    return Query(
        query_id=query_id,
        doc_id=document.doc_id,
        text=question,
        gold_start=start,
        gold_end=start + len(needle),
    )


def prose_corpus() -> Corpus:
    ingest = _document(
        "prose-ingest",
        "Ingest on-call notes",
        [
            "The ingest deploy rollback window is 45 minutes. A rollback returns the ingest workers to the previous build without approval. The release captain starts a rollback when the error rate stays above two percent for five minutes. A rollback restores the queue schema only when the migration is reversible. Destructive migrations require a forward fix instead of a rollback.",
            "Cache warmup for the ingest catalog completes in 90 seconds. The cache warmup preloads the top one thousand product pages and their category labels. Warmup runs after every deploy and after any catalog schema change. If cache warmup fails, lookups fall back to the origin database and latency rises sharply. The fallback is safe but it is not sized for peak traffic.",
            "The ingest budget abort threshold is 0.15 of the remaining allocation. Billing jobs check the threshold before each batch and reserve the estimated spend. When the budget abort threshold trips, the scheduler freezes all queued jobs until a human approves more spend. The approval is recorded in the ledger with the approver and the amount. A frozen job never resumes without a new reservation.",
            "Retry backoff for ingest jobs uses exponential delays capped at thirty seconds. A transient ingest error retries three times before the job is marked failed. The backoff starts at two seconds and doubles after each attempt. Permanent validation errors are never retried because a retry cannot repair malformed input. Failed jobs keep their original payload for inspection.",
            "The ingest primary on-call pager escalates after 7 minutes. The pager secondary responder takes over if the primary does not acknowledge. Escalation continues to the ingest manager after another 10 minutes. Every page includes the queue name, the error rate, and the last successful batch. A page without a queue name is treated as a platform incident.",
            "The ingest schema migration window is limited to 20 minutes. A migration first runs against a shadow queue and compares row counts. The migration is reversible only when it adds nullable columns or indexes. Dropping a column requires a two-release deprecation. The release captain can stop a migration at any checkpoint.",
        ],
    )
    search = _document(
        "prose-search",
        "Search on-call notes",
        [
            "The search deploy rollback window is 25 minutes. A rollback returns the query service to the previous build without approval. Search rollback keeps the existing index because rebuilding an index is slower than reverting code. The rollback command also clears the query plan cache. A rollback during an index build leaves the build paused for inspection.",
            "Search cache warmup completes in 20 seconds. The search cache warmup primes the query analyzer and the shard routing table. Warmup runs after a deploy and after any routing change. If search cache warmup fails, the first queries hit cold shards and time out. The on-call engineer can disable warmup for a single deploy.",
            "The search budget abort threshold is 0.40 of the remaining allocation. Search billing jobs check the threshold before each crawl batch. When the threshold trips, crawl scheduling pauses until a human approves more spend. The search team keeps a separate reserve for incident investigation. A paused crawl resumes at the next scheduled window.",
            "Search retry backoff uses exponential delays capped at forty-five seconds. A transient search error retries four times before the query is failed. The backoff starts at one second and doubles after each attempt. Permanent query syntax errors are never retried. Retried queries count against the same request budget.",
            "The search primary on-call pager escalates after 5 minutes. The pager secondary responder takes over if the primary does not acknowledge. Pager escalation continues to the search lead after another 10 minutes. Search pages include the affected shard and the query latency percentile. A page without a shard is treated as a routing incident.",
            "Search results are ranked by a hybrid score. The lexical search component uses BM25 and the dense component uses cosine similarity. Search rank fusion uses reciprocal rank fusion with a constant of sixty. The hybrid score is normalized before the final ordering. A missing dense vector falls back to lexical ranking.",
        ],
    )
    platform = _document(
        "prose-platform",
        "Platform on-call notes",
        [
            "The platform deploy rollback window is 30 minutes. A rollback reverts the platform control plane to the previous release. The rollback does not restore the database schema when the migration is destructive. Platform rollback also restores the previous feature flag snapshot. A rollback after a partial migration requires a database review.",
            "Platform cache warmup completes in 3 minutes. The platform cache warmup loads tenant quotas and routing policy. Warmup runs before traffic shifts to a new region. If platform cache warmup fails, the region stays out of rotation. The previous region continues serving until warmup succeeds.",
            "The platform budget abort threshold is 0.25 of the remaining allocation. Platform billing jobs check the budget threshold before each reconciliation batch. When the budget threshold trips, the reconciler pauses until a human approves more spend. The platform reserve covers control plane traffic during the pause. A pause longer than a day requires an incident review.",
            "Platform retry backoff uses exponential delays capped at two minutes. A transient platform error retries five times before the call is failed. The backoff starts at five seconds and doubles after each attempt. Permanent quota errors are never retried. Retries are jittered so a regional outage does not create a thundering herd.",
            "The platform primary on-call pager escalates after 12 minutes. The pager secondary responder takes over if the primary does not acknowledge. Pager escalation reaches the platform director after another 15 minutes. Platform pages include the affected region and the control plane version. A page without a region is treated as a global incident.",
            "The platform tenant quota is recalculated every six hours. The quota calculation reads usage from the last complete hour. A tenant above 90 percent of quota receives an advisory notification. The quota is not a hard limit until the tenant reaches 100 percent. Hard-limit enforcement happens at the API gateway.",
        ],
    )
    documents = (ingest, search, platform)
    queries = (
        _query(
            ingest,
            "prose-ingest-rollback",
            "What is the ingest deploy rollback window?",
            "The ingest deploy rollback window is 45 minutes.",
        ),
        _query(
            ingest,
            "prose-ingest-warmup",
            "How long does ingest cache warmup take?",
            "Cache warmup for the ingest catalog completes in 90 seconds.",
        ),
        _query(
            ingest,
            "prose-ingest-budget",
            "What is the ingest budget abort threshold?",
            "The ingest budget abort threshold is 0.15 of the remaining allocation.",
        ),
        _query(
            search,
            "prose-search-warmup",
            "How long does search cache warmup take?",
            "Search cache warmup completes in 20 seconds.",
        ),
        _query(
            search,
            "prose-search-pager",
            "When does the search pager escalate?",
            "The search primary on-call pager escalates after 5 minutes.",
        ),
        _query(
            search,
            "prose-search-budget",
            "What is the search budget abort threshold?",
            "The search budget abort threshold is 0.40 of the remaining allocation.",
        ),
        _query(
            platform,
            "prose-platform-pager",
            "When does the platform pager escalate?",
            "The platform primary on-call pager escalates after 12 minutes.",
        ),
        _query(
            platform,
            "prose-platform-rollback",
            "What is the platform deploy rollback window?",
            "The platform deploy rollback window is 30 minutes.",
        ),
        _query(
            platform,
            "prose-platform-retry",
            "How does platform retry backoff work?",
            "Platform retry backoff uses exponential delays capped at two minutes.",
        ),
    )
    return Corpus(name="prose", documents=documents, queries=queries)


def markdown_corpus() -> Corpus:
    billing = _markdown_document(
        "md-billing",
        "Billing Service Runbook",
        """
        # Billing Service Runbook

        The billing worker charges accounts in hourly batches and emits one ledger row per charge. The runbook covers abort policy, retry behavior, and escalation.

        ## Abort Policy

        The billing budget abort threshold is 0.15 of the remaining allocation. Each batch reads the allocation before reserving spend. A reservation is released when the batch commits or fails. The worker never starts a batch that cannot cover its estimated charge.

        ### Threshold Checks

        The worker reads the threshold from the deployment config:

        ```yaml
        abort_threshold_fraction: 0.15
        ```

        The check runs before every reservation and never mutates the ledger. A missing key stops the worker at startup instead of silently using a default.

        ## Retry Policy

        Retry backoff uses exponential delays capped at thirty seconds. A transient ledger error retries three times. The backoff starts at one second and doubles after each attempt. Permanent validation errors are sent to the dead-letter queue without a retry.

        ### Deprecated Backoff

        ### Jittered Backoff

        Jittered backoff adds up to 20 percent noise to each delay before the worker sleeps. The jitter prevents a failed ledger shard from synchronizing every retry. The delay ceiling still applies after the noise is added.

        ## Escalation

        The billing primary on-call pager escalates after 8 minutes. A secondary responder takes over if the primary does not acknowledge. Escalation reaches the billing manager after another 12 minutes. Pages include the ledger shard and the failed batch id.

        ## Reconciliation

        Reconciliation compares the charge ledger with the payment processor once per day. A mismatch above five cents opens an investigation ticket. The reconciler never retries a payment automatically. A human resolves the ticket before the next close.
        """,
    )
    api = _markdown_document(
        "md-api",
        "Token API Reference",
        """
        # Token API Reference

        Tokens are bearer credentials scoped to one workspace and one role. Every endpoint below requires an admin token unless stated otherwise.

        ## POST /v1/tokens

        Creates a scoped token and returns the secret exactly once. The response also includes the token id and expiration time. A token cannot be narrowed after creation; create a new token instead.

        ### Request Fields

        The `ttl_seconds` field accepts an integer between sixty and eighty-six thousand four hundred. Omit it to use the workspace default. The `role` field accepts reader, writer, or admin. The `workspace` field must match the caller's workspace.

        ### Errors

        A `409` means the requested scope is wider than the caller's role. A `422` means a request field is malformed. A `429` means the account exceeded its token creation rate. Errors include a machine-readable code and a human-readable message.

        ## Rate Limits

        Each account may create sixty tokens per minute. Bursts above the limit receive a retry-after header. The limit is shared by all admins in the account. Read operations have a separate limit.

        ## Revocation

        Revoking a token takes effect within five seconds. Revocation is idempotent and returns the original revocation time. Cached authorization decisions expire before the revocation propagates. A revoked token cannot be restored.

        ## Pagination

        Listing tokens returns at most one hundred records per page. The cursor expires after ten minutes. Stable ordering is by creation time and token id. A stale cursor returns a `410` and must be restarted.
        """,
    )
    rfc = _markdown_document(
        "md-rfc",
        "RFC 12: Schedule Freeze",
        """
        # RFC 12: Schedule Freeze

        This RFC defines the end-of-quarter release freeze and its exception process.

        ## Motivation

        A failed release during the quarter close blocks the finance reconciliation and delays revenue recognition. The freeze gives the finance team a stable window for the close. It also reduces the chance of a rollback during the audit.

        ## Policy

        The schedule freeze starts at 17:00 on the last Thursday of the quarter. Only reversible changes may ship during the freeze. A change is reversible when the previous release can serve traffic without a schema migration. The release captain records every exception in the change log.

        ### Exceptions

        Only the incident commander may grant a freeze exception. The exception expires when the incident closes. A security fix may bypass the freeze with approval from the security lead. Every exception requires a rollback plan.

        ## Rollback

        If a freeze is declared in error, the release captain can lift it after the finance lead confirms the close is complete. The lift is announced in the release channel. The change log keeps the original freeze record for audit.

        ## Communication

        The freeze announcement goes to every engineering channel one week before it starts. A reminder is sent on the morning of the freeze. The finance lead publishes the close status each day. The release captain owns the final lift announcement.
        """,
    )
    incident = _markdown_document(
        "md-incident",
        "Incident Response Guide",
        """
        # Incident Response Guide

        This guide covers severity, paging, retry budgets, and freeze coordination.

        ## Severity Levels

        A sev one incident is a customer-visible outage that affects more than one region. A sev two incident is degraded service with a workaround. The incident commander assigns severity within ten minutes.

        ## Page Routing

        Pager routing sends billing incidents to the billing rotation and search incidents to the search rotation. Platform incidents go to the platform rotation. A page without a service tag is routed to the platform rotation by default.

        ## Retry Budget

        The retry budget threshold is ten percent of successful requests. A service above the threshold stops retrying new requests. The retry budget is reset every minute.

        ## Freeze Coordination

        During a schedule freeze, the incident commander coordinates with the release captain. A security incident may bypass the freeze. The incident log records the bypass and the approver.
        """,
    )
    retention = _markdown_document(
        "md-retention",
        "Data Retention Standard",
        """
        # Data Retention Standard

        Every dataset has an owner, a retention period, and a deletion procedure.

        ## Billing Records

        Billing records are kept for seven years after the close of the fiscal year. Billing exports include the ledger id and the charge amount. A legal hold suspends deletion.

        ## Search Logs

        Search logs are kept for thirty days. Search logs omit the raw query text when the account enables private mode. Aggregated search metrics are kept for one year.

        ## Platform Audits

        Platform audit logs are kept for one year. Audit logs record the actor, the action, and the affected tenant. Audit exports are encrypted at rest.

        ## Deletion Requests

        A deletion request removes the object from hot and cold tier within seven days. A deletion request does not remove billing records. The deletion job emits a receipt after the cold copy is gone.
        """,
    )
    documents = (billing, api, rfc, incident, retention)
    queries = (
        _query(
            billing,
            "md-billing-abort",
            "What is the billing budget abort threshold?",
            "The billing budget abort threshold is 0.15 of the remaining allocation.",
        ),
        _query(
            billing,
            "md-billing-yaml",
            "Which YAML key stores the abort threshold fraction?",
            "abort_threshold_fraction: 0.15",
        ),
        _query(
            billing,
            "md-billing-retry-cap",
            "What is the billing retry backoff capped at?",
            "Retry backoff uses exponential delays capped at thirty seconds.",
        ),
        _query(
            billing,
            "md-billing-jitter",
            "How much noise does jittered backoff add?",
            "Jittered backoff adds up to 20 percent noise to each delay before the worker sleeps.",
        ),
        _query(
            billing,
            "md-billing-pager",
            "When does the billing pager escalate?",
            "The billing primary on-call pager escalates after 8 minutes.",
        ),
        _query(
            api,
            "md-api-ttl",
            "What range does the token ttl_seconds field accept?",
            "The `ttl_seconds` field accepts an integer between sixty and eighty-six thousand four hundred.",
        ),
        _query(
            api,
            "md-api-409",
            "What does a 409 error mean when a requested scope is wider than the caller role?",
            "A `409` means the requested scope is wider than the caller's role.",
        ),
        _query(
            api,
            "md-api-rate",
            "How many tokens can an account create per minute?",
            "Each account may create sixty tokens per minute.",
        ),
        _query(
            rfc,
            "md-rfc-freeze",
            "At what time does the schedule freeze start on the last Thursday?",
            "The schedule freeze starts at 17:00 on the last Thursday of the quarter.",
        ),
        _query(
            rfc,
            "md-rfc-exception",
            "Who may grant a schedule freeze exception?",
            "Only the incident commander may grant a freeze exception.",
        ),
    )
    return Corpus(name="markdown", documents=documents, queries=queries)


def mixed_corpus() -> Corpus:
    storage = _markdown_document(
        "mixed-storage",
        "Storage Tiering Runbook",
        """
        # Storage Tiering Runbook

        The tier migrator moves objects between hot and cold storage every night. This runbook covers eviction, restore, migration, and monitoring.

        ## Hot Tier

        Hot tier keeps objects for thirty days after the last read. The tier serves low-latency reads for active workspaces. Objects move to hot tier after a write or a read that misses cold tier.

        ### Hot Eviction

        Hot eviction starts when the hot tier reaches 85 percent capacity. Eviction moves the least recently read objects first. A pinned object is never evicted. The eviction job emits one metric per workspace.

        ## Cold Tier

        Cold tier stores objects that are unlikely to be read again. Reads from cold tier are billed per gigabyte. Cold tier is the durable copy for objects older than thirty days. The tier keeps checksums for every object.

        ### Cold Restore

        Cold restore takes about four hours for a one terabyte object. Restore requests are queued and can be cancelled before they start. A restore holds a temporary copy in hot tier until the caller deletes it. The queue is fair across workspaces.

        ## Migration

        The tier migrator moves objects in batches of five hundred. A failed batch is retried once before the migrator pauses. The migrator checks the destination checksum before deleting the source. A paused migrator pages the storage on-call.

        ## Monitoring

        Tiering dashboards show hot capacity, cold restore queue depth, and migration lag. An alert fires when hot capacity stays above 90 percent for ten minutes. Another alert fires when restore queue depth exceeds one hundred. Dashboards are reviewed in the weekly storage sync.
        """,
    )
    memo = _document(
        "mixed-memo",
        "Quarterly planning memo",
        [
            "The platform group will add six engineers in the next planning cycle. Four of the six join the storage team and two join the control plane team. The hiring plan assumes the current budget is approved. Recruiting starts after the headcount review closes.",
            "The tooling budget is capped at 240 thousand dollars for the cycle. Observability vendors account for most of the budget. Any new vendor contract above ten thousand dollars needs a written review. The review covers security, retention, and exit cost.",
            "The storage tiering launch is scheduled for the second week of the quarter. The launch depends on the cold restore queue meeting its four hour target. A launch review happens one week before the date. The review includes the rollback plan and the on-call roster.",
            "On-call compensation changes take effect at the start of the cycle. The new rate applies to primary and secondary rotations. Managers must confirm the rotation roster before payroll closes. A missed roster update is corrected in the next cycle.",
            "The platform group will run a resilience exercise in the third week. The exercise covers a regional control plane failure and a cold restore backlog. Participation is required for every on-call engineer. The exercise report goes to the reliability review.",
            "The documentation budget includes one technical writer for six months. The writer starts with the runbooks that changed most often last quarter. Storage and billing runbooks are first. The contract can be extended after the first review.",
        ],
    )
    documents = (storage, memo)
    queries = (
        _query(
            storage,
            "mixed-storage-eviction",
            "When does hot eviction start?",
            "Hot eviction starts when the hot tier reaches 85 percent capacity.",
        ),
        _query(
            storage,
            "mixed-storage-restore",
            "How long does a cold restore take?",
            "Cold restore takes about four hours for a one terabyte object.",
        ),
        _query(
            storage,
            "mixed-storage-batch",
            "How large are tier migrator batches?",
            "The tier migrator moves objects in batches of five hundred.",
        ),
        _query(
            storage,
            "mixed-storage-retention",
            "How long does hot tier keep objects?",
            "Hot tier keeps objects for thirty days after the last read.",
        ),
        _query(
            memo,
            "mixed-memo-headcount",
            "How many engineers will the platform group add?",
            "The platform group will add six engineers in the next planning cycle.",
        ),
        _query(
            memo,
            "mixed-memo-budget",
            "What is the tooling budget cap?",
            "The tooling budget is capped at 240 thousand dollars for the cycle.",
        ),
        _query(
            memo,
            "mixed-memo-launch",
            "When is the storage tiering launch scheduled?",
            "The storage tiering launch is scheduled for the second week of the quarter.",
        ),
        _query(
            memo,
            "mixed-memo-oncall",
            "When do on-call compensation changes take effect?",
            "On-call compensation changes take effect at the start of the cycle.",
        ),
    )
    return Corpus(name="mixed", documents=documents, queries=queries)


def all_corpora() -> tuple[Corpus, ...]:
    return (prose_corpus(), markdown_corpus(), mixed_corpus())
