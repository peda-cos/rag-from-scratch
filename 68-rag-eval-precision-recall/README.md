# RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance

A RAG system can fail in the retriever, in the ranking, or in the generator. This module grades all three layers with six metrics over one labeled qrels file: precision@k, recall@k, mean reciprocal rank (MRR), nDCG@k, faithfulness, and answer relevance. Three deterministic pipelines — a body-only fixed-chunk baseline, a hybrid BM25 + dense retriever, and the same hybrid retriever with a lexical joint reranker — run against an authored 16-document corpus and eight labeled queries.

The point is not a single aggregate number. The point is a per-query trace that says whether the gold document was retrieved, where it ranked, and whether the generated answer was grounded and on-topic. The demo is offline and deterministic; the only network path is the opt-in OpenAI-compatible judge. Source specification: [RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance](https://aiengineeringfromscratch.com/learn/capstone-projects/rag-eval-precision-recall).

This is the Python implementation of the spec's primary language; no parallel TypeScript port is included.

## Architecture

```mermaid
flowchart LR
  Qrels[data/qrels.json] --> Eval[Six-metric evaluator]
  Corpus[16-document corpus] --> Chunk[Chunker baseline]
  Corpus --> Hybrid[Hybrid BM25 + dense]
  Corpus --> Rerank[Lexical joint reranker]
  Chunk --> Contexts[Retrieved contexts]
  Hybrid --> Contexts
  Rerank --> Contexts
  Contexts --> Gen[Extractive generator]
  Gen --> Answer[Answer]
  Contexts --> Eval
  Answer --> Eval
  Qrels --> Eval
  Eval --> Report[Metrics + per-query diagnosis]
```

The retrieval path is deliberately split so a regression can be attributed:

1. `ChunkRetriever` indexes fixed 24-token body windows without the title or symbol. A query that exists only in the document title/symbol cannot match a chunk.
2. `HybridRetriever` indexes full documents with BM25 and a deterministic signed-hash dense vector, then fuses the two rankings with weighted reciprocal rank fusion (RRF, `k=60`).
3. `RerankRetriever` takes the hybrid top-8 and rescores every `(query, document)` pair with a joint lexical feature function: IDF-weighted coverage over all text, title, symbol, and body; query/document bigram overlap; and the hybrid-rank prior. It is a stand-in for a trained cross-encoder, not a neural model.
4. The same extractive generator reads the best-ranked context for all three variants, so answer-quality differences are not confounded by a second prompt.

| Path | Responsibility |
|---|---|
| `code/main.py` | Demo, JSON output, CLI, spec-symbol re-exports |
| `code/rageval/text.py` | Tokenizer, sentence splitter, document text, fixed windows |
| `code/rageval/metrics.py` | Precision@k, recall@k, MRR, nDCG@k |
| `code/rageval/claims.py` | Claim extraction, faithfulness, answer relevance |
| `code/rageval/judge.py` | `Judge` protocol and deterministic `MockJudge` |
| `code/rageval/qrels.py` | Qrels schema, loader, corpus consistency checks |
| `code/rageval/corpus.py` | 16 authored documents and symbols |
| `code/rageval/retrieval.py` | BM25, dense index, RRF, chunk/hybrid/rerank retrievers |
| `code/rageval/pipelines.py` | Shared `Retrieval`/`PipelineOutput`, extractive generator |
| `code/rageval/evaluation.py` | Six-metric orchestrator, aggregation, diagnosis |
| `code/rageval/provider.py` | Optional OpenAI-compatible judge |
| `data/qrels.json` | Eight queries, gold ids, graded relevance, and validated answer substrings (reference metadata, not the faithfulness target) |
| `tests/` | 53 offline tests with no network calls |

## Design Decisions

1. **One qrels file drives all six metrics.** Gold ids, graded relevance, and answer substrings live together, so retrieval and generation are graded against the same labeled unit. The substring is validated against the corpus but not used as a faithfulness target; faithfulness is always judged against retrieved context, matching the Ragas definition of supported claims over retrieved context.
2. **Per-query metrics are computed first, then macro-averaged.** Averages alone can hide a query class that always misses; the JSON payload keeps per-query retrieved ids, ranks, claims, and verdicts so a regression can be traced to one query.
3. **The baseline and the hybrid retriever see different representations on purpose.** The baseline indexes body-only fixed chunks; the hybrid indexes full documents with title and symbol. This isolates the context-loss failure the spec describes instead of confounding it with a second generator prompt.
4. **The reranker is constrained to the hybrid candidate pool.** It can reorder but not add documents, so a change in MRR or nDCG is attributable to ranking rather than recall. This follows the two-stage retrieve-then-rerank pattern described in Anthropic's contextual retrieval report.
5. **Judging sits behind a two-method protocol.** `MockJudge` keeps the demo deterministic and offline; `OpenAICompatibleJudge` is the production-shaped adapter. The mock is lexical and documented as such, while the Ragas documentation is the reference for the claim-level faithfulness and answer-relevance semantics.
6. **Tests pin mechanisms, not a quality benchmark.** The fixture headline numbers are regression assertions; they show the three mechanisms are wired correctly, not that 16 documents and eight queries generalize.

## Quickstart

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
cd 68-rag-eval-precision-recall
./verify.sh
.venv/bin/python code/main.py
.venv/bin/python code/main.py --json
```

`verify.sh` creates the ignored `.venv`, installs pinned `pytest==9.2.0` and `mypy==2.4.1`, runs all tests, type-checks `code/` under strict mypy, and smoke-runs both CLI modes. It is safe to run twice. If `pytest`, `mypy`, and the standard library are already available, `python3 code/main.py` also works without the venv.

Optional flags:

```bash
.venv/bin/python code/main.py --k 3
.venv/bin/python code/main.py --qrels data/qrels.json --json
.venv/bin/python code/main.py --judge provider   # requires credentials, see below
```

`--json` is the machine-readable contract. It includes per-query retrieved ids, answers, claims, support decisions, all metric values, and the diagnosis counts.

## What Runs Offline

Everything that produces the measured table runs offline with the Python standard library:

- the authored corpus and the JSON qrels file;
- BM25 and the signed-hash dense index;
- reciprocal rank fusion, chunking, hybrid retrieval, and the lexical reranker;
- the extractive generator;
- the deterministic mock judge;
- all six metrics, per-query diagnosis, the text demo, and JSON output;
- all 53 tests.

No test opens a socket. The provider adapter is tested through an injected fake transport. Dependency installation in `verify.sh` uses `uv`; the application evaluation path itself makes no network calls.

## Metric Definitions

Let `G` be the gold document ids for a query and `D1:k` the deduplicated top-k retrieval.

**Precision@k** is the fraction of the `k` retrieval slots that are gold:

```text
precision@k = |D1:k ∩ G| / k
```

The denominator stays `k` even when the retriever returns fewer than `k` documents. Missing slots are non-relevant, so an empty retrieval scores `0`, not `1`.

**Recall@k** is the fraction of gold documents present in the top-k:

```text
recall@k = |D1:k ∩ G| / |G|
```

**MRR** is the mean over queries of `1 / rank(first gold)`. A query whose gold documents never appear contributes `0`. The demo reports MRR over the retrieved depth (`k=5`).

**nDCG@k** uses exponential gain:

```text
DCG@k  = sum over ranks i of (2^rel_i - 1) / log2(i + 1)
IDCG@k = the same sum over all graded documents sorted by grade, truncated to k
nDCG@k = DCG@k / IDCG@k
```

The gain convention is exponential, not linear; binary relevance reduces to `1 / log2(i + 1)`. The ideal DCG uses *every* graded document, not only the retrieved ones, so missing a high-grade gold document lowers the score. This is the exponential-gain variant of the normalized DCG introduced by Järvelin and Kekäläinen; their paper also defines a linear-gain variant. The graded q4 fixture (`iam: 3`, `presign-ttl: 2`) exercises this path.

**Faithfulness** splits the answer into sentence-shaped claims and asks the judge whether each claim is supported by the retrieved context. The score is supported claims / total claims. An empty answer scores `0`; it is not faithful evidence.

**Answer relevance** asks the judge whether the answer addresses the question. The local mock returns a binary verdict, so the score is `0` or `1`; the aggregate is the mean over queries. This is intentionally simpler than Ragas' generated-question cosine method and is documented as a stand-in.

## Test Strategy

- **Primitive tests** pin the literal metric definitions: the precision `k` denominator, duplicate handling, MRR misses, binary and graded nDCG, and validation errors.
- **Judge tests** cover grounded claims, a wrong-number claim that passes token coverage but fails the numeric guard, on-topic-but-ungrounded answers, and grounded-but-off-topic answers. The last pair proves that faithfulness and relevance measure different axes.
- **Qrels tests** cover the fixture and every loader rejection branch: duplicate qids, graded/gold mismatch, non-positive grades, missing keys, malformed JSON, unknown document ids, and a gold answer substring that does not occur in a gold document.
- **Retrieval tests** cover BM25 zero-score filtering, deterministic dense rankings, RRF deduplication and weights, fixed chunk windows, the symbol-only failure, and the reranker promotion case.
- **Pipeline tests** assert aligned unique ids/contexts and that every non-empty extractive answer is supported by its retrieved contexts.
- **Evaluation and CLI tests** assert all six metrics, per-k values, diagnosis precedence, the fixture headline, JSON determinism, the schema, and clean exit codes.
- The acceptance command is `./verify.sh`: tests, strict mypy, text demo, and JSON demo.

The 53 tests are intentionally offline and small. They are regression tests for the mechanism, not a benchmark of retrieval quality.

## Measured Results

Measured locally with `./verify.sh` on the 16-document, 8-query fixture at `k=5`. The payload is deterministic: repeated runs produce identical JSON.

| Variant | P@5 | R@5 | MRR@5 | nDCG@5 | Faithfulness | Answer relevance |
|---|---:|---:|---:|---:|---:|---:|
| chunker | 0.200 | 0.875 | 0.792 | 0.807 | 0.875 | 0.250 |
| hybrid | 0.225 | 1.000 | 0.938 | 0.948 | 1.000 | 1.000 |
| hybrid+rerank | 0.225 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Diagnosis counts per variant (a query can affect more than one axis):

| Variant | Primary | Retrieval | Ranking | Grounding | Relevance |
|---|---|---:|---:|---:|---:|
| chunker | retrieval | 1 | 2 | 1 | 6 |
| hybrid | ranking | 0 | 2 | 0 | 0 |
| hybrid+rerank | healthy | 0 | 0 | 0 | 0 |

What the numbers show:

- **Hybrid beats the chunker on recall (0.875 → 1.000).** q2 is the query `MAX_PART_CONCURRENCY`. That token exists only in the `concurrency` document's title and symbol, not in its body. The body-only chunker has no chunk containing the token, so it returns no context; its faithfulness and relevance for that query are both `0`. Full-document BM25 and the dense arm see the title/symbol, and the fused ranking puts `concurrency` first.
- **The reranker beats hybrid on MRR (0.938 → 1.000) without changing recall.** For q3, the `presign-cache` document repeats "presigned URL lifetime" in its body, so hybrid ranks it first. The title-matching `presign-ttl` document is second. The joint reranker rewards the title/symbol match and promotes `presign-ttl` to rank 1. Because the reranker only reorders the hybrid top-8, it cannot lose a document that hybrid already retrieved.
- **Hybrid's MRR loss is a ranking problem, not a retrieval problem.** q4 retrieves both gold documents (`iam` first, `presign-ttl` third), so recall is complete; nDCG is `0.956` and MRR is unaffected because the first gold is already at rank 1. The diagnosis reports `ranking` for hybrid, not `retrieval`.
- **The chunker's extra failures are context loss, not just rank loss.** q1, q4, q5, q6, and q8 answers are extracted from body-only fragments that omit title terms such as "multipart", "IAM", "checksum", "storage quota", and "lifecycle". They remain faithful quotes but fail the answer-relevance check. That is why the chunker's faithfulness is `0.875` and relevance is `0.250`, while hybrid's are both `1.000`.
- **The extractive generator cannot hallucinate.** Every non-empty answer is copied from the retrieved context, so its faithfulness is `1.0` by construction. The only faithfulness loss is q2, where the chunker retrieved nothing and produced no answer. The judge's hallucination behavior is exercised separately below.

## Judge Calibration

These are measured boolean results from the local mock judge, not LLM claims:

| Input | Faithfulness | Relevance |
|---|---:|---:|
| Claim `A signed link expires after 900 seconds.` against the same sentence | supported | — |
| Claim `A signed link expires after 600 seconds.` against the 900-second sentence | unsupported (numeric guard) | — |
| Answer `MAX_PART_CONCURRENCY is 99.` with context `MAX_PART_CONCURRENCY is four.` | 0.0 | 1.0 |
| Question `MAX_PART_CONCURRENCY`, answer `Encryption uses AES-256.` with the same context | 1.0 | 0.0 |

The last two rows are the diagnostic point: an answer can be on-topic but ungrounded, or grounded but off-topic. A single "quality" score would hide which failure occurred.

## Optional Real-Provider Judge

No GPU is required. The local path is CPU-only and downloads no model. To replace the mock judge with an OpenAI-compatible chat endpoint:

```bash
export RAGEVAL_API_KEY=...             # or OPENAI_API_KEY
export RAGEVAL_MODEL=gpt-4o-mini
export RAGEVAL_BASE_URL=https://api.openai.com/v1
.venv/bin/python code/main.py --judge provider
```

`OpenAICompatibleJudge` POSTs to `/chat/completions` with `temperature: 0`, asks for exactly `yes` or `no`, and parses the first verdict token. Support and relevance use separate prompts. Empty content, an unrecognized verdict, or a malformed response raises `RuntimeError`. The adapter uses only the standard library.

The provider path is covered by tests with an injected fake transport; **no live provider was run for this module**, so no provider quality or latency numbers are claimed. In production, use a judge from a different model family than the generator and hand-grade a sample: LLM-as-judge has position, verbosity, and self-enhancement biases, so a model grading its own family's output is not neutral evidence.

To plug in a different judge, implement the two-method `Judge` protocol (`supports(claim, context)` and `addresses(question, answer)`) and pass the instance to `evaluate_pipeline(..., judge=...)` or the CLI builder.

## Limitations

- **The mock judge is lexical.** It cannot recognize a paraphrase with no shared content tokens, and it cannot detect a contradiction built from the same content words. It is a deterministic stand-in for an LLM judge, not a semantic entailment model.
- **The numeric guard is exact-match only.** It catches a changed value such as 900 → 600, but not a changed unit with the same digits.
- **The extractive generator makes faithfulness flat.** Every non-empty answer is a quote, so the pipeline cannot demonstrate a real hallucination. The judge is calibrated on injected claims instead.
- **The qrels set is a smoke set.** Eight authored queries are enough to compare the three mechanisms and pin regressions; they are not a statistically meaningful benchmark. There are no per-query-class slices (literal, paraphrased, multi-topic) in this module.
- **The reranker is a hand-tuned lexical stand-in.** Its weights were selected on this fixture. It reads the query and document jointly, but it is not a trained cross-encoder and should not be presented as one.
- **The dense arm is not learned.** Signed-hash embeddings are deterministic and cheap; they recover exact-token and near-token overlap, not general semantic similarity.
- **No live judge numbers.** Provider mode is an integration path, not a measured result.
- **The chunker is intentionally narrow.** It indexes only 24-token body windows without overlap or title context. A production chunker would tune size and overlap and likely use contextual chunk headers; the fixture isolates the context-loss failure.

## References

1. RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance — capstone specification, https://aiengineeringfromscratch.com/learn/capstone-projects/rag-eval-precision-recall
2. Kalervo Järvelin and Jaana Kekäläinen, "Cumulated gain-based evaluation of IR techniques", *ACM Transactions on Information Systems* 20(4), 2002, https://doi.org/10.1145/582415.582418
3. Ragas documentation, "Faithfulness", https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
4. Ragas documentation, "Response Relevancy", https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/
5. Anthropic, "Introducing Contextual Retrieval", https://www.anthropic.com/engineering/contextual-retrieval
