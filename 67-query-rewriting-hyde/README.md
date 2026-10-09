# Query Rewriting: HyDE, Multi-Query, and Decomposition

The query a user types is not always the query a retriever wants. This module implements three pre-retrieval rewrites and compares them on one authored corpus:

- **HyDE** writes a hypothetical answer passage, then retrieves with the passage instead of the question.
- **Multi-query** asks for several paraphrases, retrieves with each, and merges the rankings.
- **Decomposition** splits a multi-topic question into independently answerable sub-questions.
- **No rewriter** is the baseline that keeps its place in the comparison.

All three rewrites feed the same hybrid BM25 + dense retriever and the same reciprocal rank fusion (RRF). The demo is deterministic and entirely offline. Source specification: [Query Rewriting: HyDE, Multi-Query, and Decomposition](https://aiengineeringfromscratch.com/learn/capstone-projects/query-rewriting-hyde).

## Architecture

```mermaid
flowchart LR
  Q[User query] --> R{Rewriter}
  R -->|none| I[Original query]
  R -->|HyDE| H[Capped hypothetical passage]
  R -->|multi-query| M[Paraphrases after Jaccard guard]
  R -->|decompose| D[Sub-questions after over-split guard]
  I --> P[Retrieve per rewritten query]
  H --> P
  M --> P
  D --> P
  P --> B[BM25 top-10]
  P --> V[Hash-embedding top-10]
  B --> F[Weighted RRF, k=60]
  V --> F
  F --> U[RRF across rewrite queries]
  U --> K[Top-k]
  K --> E[Metrics, per-case winner]
```

The fusion is deliberately two-level. Inside one retrieval, BM25 and dense ranks are fused. Across rewrites, the per-query hybrid rankings are fused again. A document that multiple rewrites surface independently is promoted, which is the mechanism RAG-Fusion calls rank fusion over generated queries.

| Path | Responsibility |
|---|---|
| `code/main.py` | Demo, winner table, JSON output, CLI, optional provider mode |
| `code/queryrewrite/llm.py` | `LLM` protocol, lookup-backed `MockLLM`, deterministic fallback |
| `code/queryrewrite/rewriters.py` | `IdentityRewriter`, `HyDERewriter`, `MultiQueryRewriter`, `DecomposeRewriter`, guards |
| `code/queryrewrite/retriever.py` | Hybrid BM25 + dense retrieval with rank provenance |
| `code/queryrewrite/bm25.py` | Field-weighted Okapi BM25 inverted index |
| `code/queryrewrite/embedding.py` | Deterministic signed-hash embedder and cosine similarity |
| `code/queryrewrite/dense.py` | Exhaustive cosine index with stable tie-breaking |
| `code/queryrewrite/fusion.py` | Weighted RRF with within-list deduplication |
| `code/queryrewrite/pipeline.py` | `retrieve_with_rewriter`: rewrite, retrieve, fuse, return provenance |
| `code/queryrewrite/evaluation.py` | Recall@k, MRR@k, complete rank, aggregate summary, winner selection |
| `code/queryrewrite/provider.py` | Optional OpenAI-compatible chat adapter, stdlib `urllib` only |
| `code/queryrewrite/corpus.py` | 14 authored documents, 4 labeled cases, mock LLM outputs |
| `tests/` | 69 offline tests: tokenization, retrieval, fusion, rewrites, pipeline, provider, CLI |

## Quickstart

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
cd 67-query-rewriting-hyde
./verify.sh
.venv/bin/python code/main.py
.venv/bin/python code/main.py --json
```

`verify.sh` creates the ignored `.venv`, installs the pinned development dependencies, runs pytest, type-checks `code/` with strict mypy, and smoke-runs both demo modes. It is safe to run twice.

`--json` is the machine-readable contract used by the tests. `--limit` changes both retrieval depth and the evaluation cutoff. The default is 5.

## What Runs Offline

Everything that produces the measured tables runs offline:

- the authored 14-document corpus and four labeled queries;
- the lookup-backed mock LLM and its synonym-expansion fallback;
- BM25 indexing and search;
- hash embeddings, cosine search, and RRF;
- all three rewriters, their caps and deduplication guards;
- the two-level retrieval pipeline and all metrics;
- the CLI, JSON output, and all 69 tests.

No test opens a socket. The provider adapter is tested with an injected fake transport, not a live model. The only network path in the application runtime is `--llm provider`, which is opt-in; dependency installation in `verify.sh` uses `uv` and does not touch the application code path.

## Test Strategy

- **Primitive tests** cover the tokenizer, stemmer, field-weighted BM25, signed-hash embeddings, cosine guards, RRF deduplication, and weighted ties.
- **Guard tests** use fixed LLM doubles to force duplicate paraphrases, over-splitting, empty rewrites, and character caps.
- **Pipeline tests** use a stub retriever to assert that every rewritten query is called once, weights are forwarded, per-query provenance is preserved, and a document seen by two lists is promoted by fusion.
- **CLI tests** assert the JSON schema, deterministic repeat output, clean errors for invalid limits and missing credentials, and the four headline outcomes: HyDE wins phrasing, multi-query wins paraphrase, decomposition wins multi-topic, and the baseline wins the atomic case.
- **Provider tests** inject a fake transport and never open a socket; they assert request shape, prompt content, list parsing, and malformed-response errors.

The acceptance test is `./verify.sh`: tests, strict mypy, text demo, and JSON demo. The suite is run twice in this repository and once from a fresh copy without caches to check the quickstart.

## Measured Results

Measured locally with `./verify.sh` and `code/main.py --json` on the 14-document fixture, top-5, default settings. The payload is deterministic: repeated runs produce identical JSON.

Metrics:

- **best**: rank of the first gold document in the top-5, or `-` if no gold appears.
- **complete**: rank at which every gold document has appeared, or `-` if coverage is incomplete.
- **Recall@5**: fraction of gold documents present in the top-5. Multi-topic cases have two gold documents.
- **MRR@5**: mean reciprocal rank across gold documents. For a single-gold case this is `1 / rank`; for a two-gold case it averages both reciprocal ranks.

| Case | Strategy | Best | Complete | Recall@5 | MRR@5 |
|---|---|---:|---:|---:|---:|
| phrasing-mismatch | none | 3 | 3 | 1.00 | 0.333 |
| phrasing-mismatch | hyde | **1** | **1** | **1.00** | **1.000** |
| phrasing-mismatch | multi-query | - | - | 0.00 | 0.000 |
| phrasing-mismatch | decompose | 3 | 3 | 1.00 | 0.333 |
| paraphrase-variance | none | 4 | 4 | 1.00 | 0.250 |
| paraphrase-variance | hyde | - | - | 0.00 | 0.000 |
| paraphrase-variance | multi-query | **1** | **1** | **1.00** | **1.000** |
| paraphrase-variance | decompose | 4 | 4 | 1.00 | 0.250 |
| multi-topic | none | 1 | 4 | 1.00 | 0.625 |
| multi-topic | hyde | 1 | - | 0.50 | 0.500 |
| multi-topic | multi-query | 2 | - | 0.50 | 0.250 |
| multi-topic | decompose | 1 | **2** | **1.00** | **0.750** |
| atomic-identifier | none | 1 | 1 | 1.00 | 1.000 |
| atomic-identifier | hyde | - | - | 0.00 | 0.000 |
| atomic-identifier | multi-query | 1 | 1 | 1.00 | 1.000 |
| atomic-identifier | decompose | 1 | 1 | 1.00 | 1.000 |

| Strategy | Recall@5 | MRR@5 | Top-1 | Complete@5 | LLM calls | Retrieval calls |
|---|---:|---:|---:|---:|---:|---:|
| none | 1.000 | 0.552 | 0.50 | 1.00 | 0 | 1.00 |
| hyde | 0.375 | 0.375 | 0.50 | 0.25 | 1 | 1.00 |
| multi-query | 0.625 | 0.562 | 0.50 | 0.50 | 1 | 3.00 |
| decompose | 1.000 | 0.583 | 0.50 | 1.00 | 1 | 1.25 |

What the numbers show:

- **HyDE wins the phrasing-mismatch case**, moving `abort-upload` from rank 3 to rank 1. The hypothetical passage uses the corpus's own vocabulary (`AbortMultipartOnFail`, multipart, retry budget), so the lexical arms see the right region. It also **loses the atomic case**: the mock invents a KMS passage for a `PresignUrl` question, and the gold document disappears from the top-5. That is the hallucinated-identifier failure mode, not a hidden success.
- **Multi-query wins the paraphrase-variance case**, moving `lifecycle-expiry` from rank 4 to rank 1. Its expansion harms the phrasing case because the paraphrases drift to other upload topics; RRF cannot recover a gold document that no paraphrase retrieves.
- **Decomposition wins the multi-topic case**, raising complete coverage from rank 4 to rank 2 and MRR from 0.625 to 0.750. It does not change the atomic case because the mock returns the question unchanged and the over-split guard preserves it.
- **The baseline is already strong on recall@5**, so aggregate recall is a weak summary of rewrite value. The per-case rank changes are the point. No strategy wins every case; choosing per query is the production pattern, and this module leaves that selector to the follow-on lesson.
- **A full four-case demo took 0.07 s mean over five process launches** on the local Linux x86-64 machine. That is an offline demo measurement, not a service SLO and not a provider latency claim.

## How the Strategies Work

### HyDE

`HyDERewriter` sends the question through the HyDE prompt, then caps the result at two sentences and 280 characters. It returns the capped text as the only retrieval query, plus the original question for provenance. The cap is not cosmetic: the HyDE paper notes that the generated document can contain false details; the encoder is supposed to filter them, but a long passage accumulates more noise.

The demo passes `bm25_weight=0.5` for HyDE. BM25 rewards exact token overlap, and a hallucinated identifier becomes a high-weight token that does not occur in the corpus. Lowering the lexical arm's weight relative to the dense arm is the mitigation described in the lesson's failure modes. With a real learned encoder, the balance would need re-tuning on labeled data.

### Multi-query

`MultiQueryRewriter` requests three paraphrases. It keeps a rewrite only when its token-set Jaccard similarity to every already-kept rewrite is below 0.75. If the model returns near-identical paraphrases, the duplicates are recorded in `dropped`; if nothing survives, the original query is used. That is the convergence guard: three copies of the same query would give RRF three identical lists and no new coverage.

### Decomposition

`DecomposeRewriter` asks for independently answerable sub-questions, deduplicates at Jaccard 0.8, caps the list at four, and collapses the whole decomposition back to the original query when the mean pairwise Jaccard of the kept sub-questions is at least 0.5. The collapse is the over-split guard. An atomic question should not be fanned out into invented facets; when the model over-splits, the system should degrade to the baseline rather than rank the same document below a crowd of near-duplicates.

The fallback decomposer splits clauses on `and`/`plus`/`;` and only decomposes when at least two clauses each contain two content words. It does not invent sub-questions for a single-clause query.

### RRF

`rrf` implements the Cormack et al. formula with `k=60` and optional per-list weights:

```text
score(d) = sum over rankings r of weight(r) / (k + rank_r(d))
```

Each list is deduplicated internally. Ties are broken by document id, so the output is stable across runs. The hybrid retriever fuses BM25 and dense lists with weights; the pipeline fuses the rewritten-query lists with default weights. The first-level weights are tunable per request, which is how the HyDE demo lowers BM25 to 0.5.

### Mock LLM

`MockLLM` is a lookup table keyed by the exact fixture query. Each entry contains one hypothetical passage, three paraphrases, and a decomposition. For an unknown query, it uses a deterministic fallback:

- HyDE: content words expanded through a synonym map (`fail` → `abort`, `budget` → `retry budget`, `gone` → `exhausted`) wrapped in a documentation-shaped sentence.
- Multi-query: five templates over the expanded words, filled to the requested count without duplicates.
- Decomposition: clause splitting and question shaping, returning the input unchanged when it cannot find two substantial clauses.

The mock is a test double for the rewrites, not a model. It makes the retriever comparison reproducible and keeps the tests offline.

## Optional Real-Provider Mode

No GPU is required. The local path is CPU-only and needs no model download. To replace the mock LLM with an OpenAI-compatible chat endpoint:

```bash
export REWRITE_API_KEY=...            # or OPENAI_API_KEY
export REWRITE_MODEL=gpt-4o-mini
export REWRITE_BASE_URL=https://api.openai.com/v1
.venv/bin/python code/main.py --llm provider
```

`OpenAICompatibleLLM` POSTs to `/chat/completions` with `temperature: 0`, parses the numbered list for paraphrase and decomposition prompts, strips a surrounding Markdown fence, and raises on empty or malformed content. It uses only the standard library. The request and response parsing are covered by tests with a fake transport; no live provider was run for this module, so no quality or latency numbers are claimed for provider mode.

To replace the dense arm with a real encoder, pass any callable with the `Embedder` shape to `build_retriever`:

```python
from queryrewrite.corpus import DOCUMENTS
from queryrewrite.retriever import build_retriever

def encode(text: str) -> list[float]:
    ...  # call the embedding service or local model; return a fixed-length vector

retriever = build_retriever(DOCUMENTS, embed=encode)
```

The index is exhaustive cosine search, so a larger corpus should replace `DenseIndex` with an ANN implementation before this becomes a production retrieval path.

## Design Decisions

**Deterministic local core.** The fixture, mock LLM, hash embedder, and tie-breakers are all deterministic. This makes the per-case winners reproducible and lets the tests assert exact rank changes instead of approximate scores. The trade-off is that the numbers measure pipeline mechanics on a small authored corpus, not model quality.

**Pure standard library.** There is no NumPy or network SDK dependency. BM25, hashing, cosine, RRF, metrics, and the provider client are small enough to read directly. The dense arm is a signed-hash bag-of-words projection (128 dimensions), so it is a lexical proxy, not a learned semantic encoder. Both retrieval arms therefore share vocabulary sensitivity; the demo still shows rank changes because the rewrites change the vocabulary and the fusion changes the order.

**Two-level fusion.** Fusing BM25 and dense ranks per query and then fusing rewrite rankings is the smallest design that supports all three strategies. It also preserves provenance: each `HybridHit` records both arm ranks and scores, and each `RewriteRun` records the per-query rankings. That makes the failure cases explainable rather than just a final list.

**Guards before fan-out.** HyDE is capped; multi-query deduplicates; decomposition collapses over-splits. These are the three failure modes from the specification, implemented as code paths with tests rather than prose. The guards do not make the strategies universally safe: HyDE can still hallucinate, and the Jaccard thresholds are fixture-tuned.

**Keep the baseline visible.** The no-rewriter strategy is a first-class row in every table and a test fixture. A rewrite is only interesting if it improves a case relative to this row, and the atomic case exists to show a regression.

**One module, no sibling imports.** The retriever is independently implemented from the lesson-65 shape rather than imported. This keeps the module runnable on its own and makes the retrieval budget explicit. It also means fixes to the sibling retriever are not shared, which is correct for a portfolio module and wrong for a monorepo library.

## Limitations

- **Small authored fixture.** 14 documents, four queries, four labels. The cases are designed to exercise three failure modes; they are not a benchmark. No confidence interval or human relevance study is reported.
- **The mock is not a language model.** The lookup table cannot exhibit paraphrase diversity, hallucination variability, or prompt sensitivity. It exercises the pipeline, not the model. Provider mode is the swap-in path, but its outputs are unmeasured here.
- **The dense arm is lexical.** `hash_embed` is a signed hashing trick over stemmed tokens, not a bi-encoder. It can be fooled by synonym gaps just like BM25, and its 128 dimensions collide. A real encoder would change every rank in the tables.
- **BM25 and dense are correlated.** Both consume the same tokens, so the "hybrid" is less complementary than BM25 + a learned encoder. This makes the retriever a conservative testbed for rewriting: gains that survive here are not automatically larger on a production hybrid.
- **No reranker.** The ACL 2025 decomposition study pairs decomposition with a cross-encoder reranker and reports that reranking restores precision after fan-out. This module stops at RRF; adding a reranker is lesson 66/69 integration, not part of this standalone build.
- **No original-query retention in normal decomposition.** Ammann et al. define the retrieval set as the original query plus all sub-questions. Here, `DecomposeRewriter` returns sub-questions only and restores the original query when the over-split guard fires or the model returns nothing. This keeps the head-to-head comparison clean but is a deliberate deviation from the paper.
- **No selector, cache, or parallel retrieval.** All rewrites run for each case in the demo; the production pattern of choosing a strategy per query, caching by query hash, and running retrievals concurrently is described but not implemented. Retrieval calls are sequential and their count is reported instead of a latency estimate.
- **Retrieval metrics only.** There is no answer generation, no faithfulness evaluation, and no end-to-end QA score. `best`, `complete`, recall, and MRR say whether the evidence was reachable, not whether a generator used it correctly.
- **Provider mode is unmeasured.** The adapter's contract is tested with an injected transport. No API key is present in the repository and no live request is made by `verify.sh`. A real deployment also needs rate-limit handling, retries, and prompt/version pinning; those are outside this module.
- **English and hand-authored.** Tokenization, the stemmer, the synonym table, and the labels are English-specific. The Jaccard thresholds are tuned to this vocabulary and should be re-measured on a new corpus.
- **Single-language core build.** This is the Python implementation; there is no TypeScript port, per the one-language brief. The five exercises are also out of scope: no RAG-Fusion rerank, step-back strategy, atomic-query classifier, live-provider latency measurement, or confidence threshold is implemented.

## References

1. Luyu Gao, Xueguang Ma, Jimmy Lin, and Jamie Callan. "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE). ACL 2023; arXiv:2212.10496. <https://arxiv.org/abs/2212.10496> — hypothetical-document generation, the encoder's role in filtering false details, and the zero-shot dense-retrieval motivation.
2. Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods." SIGIR 2009. <https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf> — the `1 / (k + rank)` fusion formula and the `k=60` default.
3. Zackary Rackauckas. "RAG-Fusion: a New Take on Retrieval-Augmented Generation." arXiv:2402.03367, 2024. <https://arxiv.org/abs/2402.03367> — multiple generated queries plus RRF, and the warning that generated queries can stray off topic.
4. Paul J. L. Ammann, Jonas Golde, and Alan Akbik. "Question Decomposition for Retrieval-Augmented Generation." ACL 2025 Student Research Workshop. <https://aclanthology.org/2025.acl-srw.32/> — decomposition into independently answerable sub-questions, original-query retention, reranking for precision, and the over-splitting/latency limitations.
5. LlamaIndex. "Query Transformations." <https://docs.llamaindex.ai/en/stable/optimizing/advanced_retrieval/query_transformations/> — single-step versus multi-step query transformations and the HyDE/decomposition integration patterns.

## License

MIT. See [LICENSE](LICENSE).
