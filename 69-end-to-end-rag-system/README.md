# End-to-End RAG System

Six components proved in isolation do not prove a system. This module wires a chunker, hybrid retriever, query rewriter, trained cross-encoder reranker, cited answer generator, and six-metric evaluator into one offline pipeline, then runs a self-terminating demo over a locked fixture corpus.

The demo is a regression gate, not a benchmark: it trains the reranker, runs four labeled queries through four ablation stages, prints per-query traces and a metrics table, and exits non-zero when any threshold or dominance check fails. The default answer generator is extractive, so it cannot invent text; every emitted claim carries a `[doc_id:chunk_index]` anchor. A rank-1 confidence threshold and a content-overlap check produce `I do not know` instead of an unsupported answer.

This is the Python implementation of the [source specification](https://aiengineeringfromscratch.com/learn/capstone-projects/end-to-end-rag-system). No parallel language port is included.

## Architecture

```mermaid
flowchart LR
  Corpus[18-document corpus] --> Chunk[Recursive chunker]
  Chunk --> Index[BM25 + hashed dense]
  Query[User query] --> Rewrite[Heuristic rewriter]
  Rewrite --> Retrieve[Hybrid RRF retriever]
  Index --> Retrieve
  Retrieve --> Rerank[Trained cross-encoder]
  Rerank --> Gen[Cited generator]
  Query --> Gen
  Gen --> Answer[Answer + anchors]
  Answer --> Eval[Six-metric eval]
  Qrels[Locked qrels] --> Eval
  Eval --> Report[Exit-code gate + JSON trace]
```

Stage contracts are stable; every stage is replaceable through a structural protocol in `code/pipeline/pipeline.py`:

| Stage | Input | Output |
|---|---|---|
| `Chunker` | `Document` text | `Chunk` records with source offsets and anchors |
| `Rewriter` | query string | `RewriteResult` with weighted retrieval queries |
| `Retriever` | queries and weights | ranked `Candidate` records with BM25/dense provenance |
| `Reranker` | query, candidates | `RankedChunk` records with confidence scores |
| `Generator` | query, top-k chunks | answer string with citation anchors |
| `evaluate` | pipeline, qrels, `k` | per-query rows and macro metrics |

`Pipeline.query` runs rewrite, retrieve, rerank, and generate in order, returning `Result.answer`, `Result.top_k` (the reranked chunks), and `Result.latency_ms_per_stage`. The `Result` also keeps the full candidate pool and rewrite output so the demo can print an attributable trace.

### File layout

| Path | Responsibility |
|---|---|
| `code/main.py` | Demo configuration, thresholds, ablation eval, query traces, text/JSON CLI |
| `code/pipeline/types.py` | Immutable `Document`, `Chunk`, `Qrel`, `Candidate`, `RankedChunk`, `Result` |
| `code/pipeline/text.py` | Tokenization, stemming, sentence splitting, coverage, citations, numbers |
| `code/pipeline/chunking.py` | Recursive, sentence, and fixed-window chunkers with locked config |
| `code/pipeline/data.py` | Strict JSON loaders, anchor validation, qrels lock, training-leak guard |
| `code/pipeline/retrieval.py` | Field-weighted BM25, hashed dense index, weighted RRF, hybrid index |
| `code/pipeline/rerank.py` | 13 pair features, listwise-trained cross-encoder, identity ablation |
| `code/pipeline/rewrite.py` | Deterministic mock LLM and HyDE / multi-query / decompose rewriter |
| `code/pipeline/generate.py` | Extractive two-chunk generator with citations and refusal |
| `code/pipeline/metrics.py` | Precision@k, recall@k, MRR, nDCG@k, faithfulness, answer relevance |
| `code/pipeline/provider.py` | Opt-in OpenAI-compatible generator adapter |
| `data/corpus.json` | 18 authored cache/build-system documents, 19 chunks after splitting |
| `data/qrels.json` | Four labeled queries, graded relevance, gold answer substrings, chunker lock |
| `data/rerank_train.json` | Seven listwise groups, 21 `(query, chunk, relevance)` triples |
| `tests/` | 101 offline tests covering primitives, stages, fixtures, eval, and CLI |

## Design Decisions

1. **One orchestrator, explicit protocols.** The wiring lives in `Pipeline`; each stage can be replaced independently. This keeps latency attribution and ablation construction in one place instead of spreading stage order across the demo.
2. **Anchors are the unit of evaluation.** Every `Chunk` carries `doc_id`, `chunk_index`, and exact character offsets. Qrels, passage metrics, citations, and the training file all use the same `doc_id:chunk_index` anchor, so a retrieval change cannot silently relabel relevance.
3. **The chunker configuration is locked in the qrels file.** `validate_qrels` compares the qrels header against the active `Chunker` and rejects drift. If chunk boundaries move, existing gold anchors are no longer trusted.
4. **Retrieval is lexical first, dense second, fused by rank.** BM25 handles exact identifiers such as `CACHE_TOKEN_TTL`; the hashed dense arm adds a second ranking view; weighted reciprocal rank fusion combines them without calibrating raw scores. RRF uses `k=60`, the value from the original RRF paper.
5. **The reranker sees the query and candidate jointly.** It is a small feature-based cross-encoder, not a transformer: 13 pair features (IDF-weighted coverage, title/symbol coverage, bigrams, exact phrase, sentence coverage, trigram overlap, proximity, density, length fit, position) feed a tanh hidden layer trained with a listwise softmax objective. No document vector is cached apart from the query. It is fast and deterministic on the fixture; it is explicitly a stand-in for a real cross-encoder.
6. **The rewriter is heuristic and inspectable.** Query shape selects HyDE for short queries, decomposition for conjunction-bearing queries, and multi-query otherwise. The mock LLM is template-driven, so the demo is reproducible; the branch logic and weighted retrieval interface are the production-shaped parts.
7. **Generation is extractive by default.** The generator selects up to two chunks by content-token overlap, quotes the best-matching sentence from each, and appends its anchor. Refusal triggers when rank-1 confidence is below the corpus threshold, when no ranked chunk has any query overlap, or when no sentence clears the minimum overlap.
8. **The eval is staged and per-query.** Four configurations share the same corpus, chunker, generator, and top-k budget: BM25 only (`chunker`), hybrid (`hybrid`), hybrid plus rewrite (`hybrid+rewrite`), and the full pipeline with reranking (`full`). Every metric is computed per query before macro-averaging, so a regression can be traced to a query and a stage.
9. **Training and eval queries are separated by a lexical guard.** `load_training` rejects any training query whose content-token Jaccard against an eval query is at least `0.33`. The guard catches reused and near-duplicate phrasings; because it is lexical, it is documented as a guard rather than a semantic proof.

## Quickstart

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
cd 69-end-to-end-rag-system
./verify.sh
.venv/bin/python code/main.py
.venv/bin/python code/main.py --json
```

`verify.sh` creates the ignored `.venv`, installs pinned `pytest==9.2.0` and `mypy==2.4.1`, runs all 101 tests, type-checks `code/` under strict mypy, and smoke-runs both CLI modes. It is safe to run twice.

The application itself uses only the Python standard library, so `python3 code/main.py` works without the dev environment.

Exit codes:

- `0`: the full pipeline meets every threshold, does not regress against any ablation, and refuses the off-topic query;
- `1`: a named threshold, dominance check, or refusal check failed;
- `2`: invalid configuration or provider setup error.

`--json` is the machine-readable contract. It contains the chunker lock, corpus and training counts, three query traces with candidate provenance and per-stage latency, all four aggregate metric sets, per-query rows, the dominance delta table, the off-topic refusal result, and the failure list.

## What Runs Offline

The default path opens no sockets:

- the authored 18-document corpus and JSON qrels;
- recursive chunking and anchor construction;
- field-weighted BM25 and the signed-hash dense index;
- weighted RRF, heuristic rewriting, and the mock LLM;
- the 13-feature cross-encoder and its 200-epoch training loop;
- the extractive generator, refusal policy, and all six metrics;
- the text demo, JSON report, and all tests.

The test suite replaces `urllib.request.urlopen` with an in-process fake for the provider transport tests. No test requires a token, a network connection, or a GPU, and dependency installation is the only networked step in `verify.sh`.

## Optional Real Generator

The mock generator remains the default. To send the same prompt template to an OpenAI-compatible chat endpoint:

```bash
export OPENAI_API_KEY="your-key"              # or RAG69_API_KEY
export OPENAI_BASE_URL="https://api.openai.com/v1"  # optional
export RAG69_MODEL="gpt-4o-mini"              # optional
.venv/bin/python code/main.py --generator provider
```

The adapter is `OpenAICompatibleGenerator` over `UrllibChatTransport`. It uses the spec's prompt template, injects enumerated snippets with anchors, applies the same rank-1 refusal threshold before calling the provider, and rejects empty responses. Provider output is not constrained to be extractive, so the demo's faithfulness threshold may fail for a grounded but paraphrased answer: the local lexical faithfulness proxy rewards copied context, not semantic entailment. The provider path was not benchmarked here; no provider latency or quality number is claimed.

The other simulated components have clear replacement points but no provider adapter in this module:

- replace `DenseIndex` with a real bi-encoder index while keeping the `search(query, limit)` contract;
- replace `CrossEncoderScorer` with a sentence-transformers cross-encoder while keeping `scores(query, chunks) -> list[(confidence, raw_score)]`;
- replace `MockLLM` with a real LLM implementing `hypothetical_document`, `paraphrases`, and `decompose`.

## Metrics

For a query with gold anchor set `G`, deduplicated retrieved anchors `D`, and cutoff `k=4`:

```text
precision@k = |D[1:k] intersect G| / k
recall@k    = |D[1:k] intersect G| / |G|
MRR         = mean(1 / rank of first gold anchor)
nDCG@k      = DCG@k / IDCG@k, gain = 2^grade - 1, discount = log2(rank + 1)
faithfulness = supported claims / total claims
answer relevance = query content tokens present in the answer / query content tokens
```

Precision keeps `k` in the denominator, so returning fewer than `k` chunks cannot inflate it. Recall is computed over all gold anchors, including anchors outside the top-k. nDCG uses exponential gain and the full graded ideal, so a missing high-grade anchor lowers the score even when the remaining top-k is ordered correctly.

Faithfulness follows the [Ragas definition](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/): split the answer into claims, check each claim against retrieved context, and divide supported claims by total claims. The local judge is lexical (content-token coverage plus a numeric guard) instead of an LLM. Answer relevance here is query-token coverage, not Ragas' generated-question cosine method; the stand-in is chosen for deterministic offline execution and is documented as a limitation.

## Measured Results

Measured locally with `./verify.sh` and `code/main.py --json` on the fixture. The run is deterministic: repeated invocations produce identical metrics, answers, and rankings.

Corpus: 18 documents to 19 chunks. Reranker: 7 groups / 21 triples, 200 epochs, training loss `1.127 -> 0.796`. Eval: four qrels at `k=4`, candidate pool `top_n=8`.

| Stage | P@4 | R@4 | MRR | nDCG@4 | Faithfulness | Answer relevance |
|---|---:|---:|---:|---:|---:|---:|
| `chunker` (BM25 only) | 0.312 | 0.750 | 0.500 | 0.569 | 1.000 | 0.690 |
| `hybrid` | 0.312 | 0.750 | 0.500 | 0.569 | 1.000 | 0.690 |
| `hybrid+rewrite` | 0.312 | 0.750 | 0.500 | 0.569 | 1.000 | 0.690 |
| `full` | 0.375 | 1.000 | 0.750 | 0.819 | 1.000 | 0.773 |

What the numbers show, and what they do not:

- **The full pipeline strictly wins on five of six metrics and ties on the sixth.** Faithfulness is already at the extractive ceiling of `1.000` for every stage, so a strict win is impossible there. The demo gate requires no regression against any ablation and at least five strict wins over the BM25-only stage.
- **The measured end-to-end lift comes from reranking one query on this fixture.** The BM25-only, hybrid, and hybrid-plus-rewrite rows are identical at `k=4`. The first stage misses `cache-key:0`, the only gold chunk for q1, at all three ablation levels; the other three queries already rank their first gold at rank 1 or 2. The trained reranker promotes q1's gold chunk to rank 1, which changes every retrieval-side metric; q4 is already at rank 1 and its per-query metrics do not change. This is a real measured result, not evidence that hybrid retrieval or rewriting is useless; it shows the four-query smoke set lacks the query class where those stages separate.
- **The generator is grounded by construction.** Every non-empty full-pipeline answer is copied from retrieved sentences and every claim carries an anchor. For example, q3 emits `Deleting an object adds it to the garbage collection queue. [deletion-queue:0] Garbage collection waits 24 hours after deletion. [gc:0]`. Faithfulness therefore cannot detect hallucination in the mock; it is a guard for the optional provider path.
- **Refusal is exercised separately.** The off-topic query `what is the airspeed velocity of an unladen swallow` returns `I do not know`: rank-1 confidence is `0.464`, below the `0.60` threshold, and every retrieved chunk has zero query-token coverage. This is distinct from the threshold gate and is asserted in the test suite.
- **Latency is local CPU latency.** On this machine, the three traced queries spend roughly 0.02 ms in rewriting, 1.2-1.4 ms retrieving, 1.5-1.9 ms reranking, and 0.3-0.4 ms generating. These are fixture-scale timings for in-process Python, not a production latency budget.

Thresholds are regression gates pinned to the measured fixture values: `precision@4 >= 0.375`, `recall@4 >= 1.000`, `mrr >= 0.750`, `nDCG@4 >= 0.816`, `faithfulness >= 1.000`, `answer_relevance >= 0.772`. A failing metric is named in the printed report and in `failures` in JSON.

## Test Strategy

The 101 tests are offline and deterministic. They check mechanisms and invariants, not a quality benchmark:

- **Primitives:** tokenizer identifier handling, stemming, sentence splitting, coverage, Jaccard, citation stripping, numeric extraction, sigmoid stability.
- **Chunking:** order-preserving spans, source-offset round trips, target bounds, word-boundary hard splits, sentence packing, fixed windows with overlap, config validation, duplicate document rejection.
- **Retrieval:** BM25 symbol ranking, unseen-term behavior, dense determinism, normalized hashed embeddings, RRF formula/dedup/weights, candidate provenance, multi-query fusion.
- **Reranking:** feature bounds, relevant-versus-irrelevant separation, decreasing listwise loss, seed determinism, validation, reranker ordering and truncation, identity calibration.
- **Rewriting:** heuristic strategy selection, HyDE output shape, multi-query distinctness and weights, decomposition, fallback, validation.
- **Generation:** per-sentence anchors, two-chunk cap, score and overlap refusal, empty ranking, duplicate ranked anchors, best-sentence selection.
- **Data integrity:** fixture loading, canonical anchors, chunker-lock mismatch, unknown/missing gold anchors, gold substring validation, duplicate qids, malformed corpus, candidate-label validation, exact and near-duplicate training/eval queries.
- **Pipeline and eval:** stage order via fakes, empty retrieval, budget validation, mismatched rewrite weights, metric formulas, per-query aggregation, citation-to-retrieval consistency, threshold failures, JSON determinism, text/JSON CLI exit codes, provider credential error path.
- **Acceptance:** `./verify.sh` runs tests, strict mypy, and both CLI modes.

The test count is intentionally above the flagship minimum. Coverage focuses on rejection paths and cross-file invariants because those are the failures that silently corrupt an eval.

## Limitations

- **Tiny fixture, narrow claim.** Eighteen documents and four queries cannot establish generalization. The metrics are deterministic regression gates for this fixture.
- **Dense retrieval is hashing, not semantics.** The signed-hash embedding captures token and character-trigram overlap. It does not learn synonyms, so the dense arm is a deterministic second view, not a neural bi-encoder.
- **The cross-encoder is feature-based.** It scores query/chunk pairs jointly and trains with a listwise objective, but it is not a transformer and does not use contextual embeddings. Its confidence threshold is calibrated to this fixture.
- **The rewriter branches are not all exercised by the eval.** All four eval queries are long enough to select multi-query. HyDE and decomposition are covered by unit tests, not by the four-query metric table.
- **Hybrid and rewrite ablations tie the BM25 baseline at `k=4`.** The full pipeline still passes the no-regression gate, but the fixture does not demonstrate a hybrid or rewriting gain. A larger query set with identifier-heavy and conjunction-heavy queries would be required.
- **Faithfulness and answer relevance are lexical proxies.** They can reject a correct paraphrase and cannot detect every semantic contradiction. They are deterministic and local by design; the Ragas LLM-based definitions are the production reference.
- **Training/eval separation is lexical.** The Jaccard guard rejects obvious reuse but cannot prove semantic disjointness. The corpus is single-domain, so topical overlap between training and eval is unavoidable.
- **No streaming.** The pipeline returns a complete answer after each stage. Streaming generation is out of scope; answer-level metrics operate on the final string either way.
- **Offline LLM latency is constant time.** The mock has no network or model latency, so the measured per-stage table is CPU work only.
- **The provider path is untested against a live service.** Its transport and prompt construction are unit-tested with fakes; no live provider call is made in this repository.

## References

Used for design and metric semantics:

1. [End-to-End RAG System capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/end-to-end-rag-system) — stage list, generator contract, demo thresholds, failure modes.
2. [Anthropic, Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — BM25 plus embeddings with rank fusion, then retrieve-and-rerank; also the basis for keeping lexical and dense views separate.
3. [Cormack, Clarke, and Büttcher, Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) — the `1/(k + rank)` fusion formula and the `k=60` default used in `retrieval.py`.
4. [Ragas, Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) and [Response Relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/) — claim-level faithfulness as supported claims over retrieved context, and the distinction between groundedness and answer relevance.
5. [Sentence Transformers, Retrieve & Re-Rank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) — two-stage retrieve-then-rerank pattern and the reason cross-encoders are applied to a candidate pool rather than a whole corpus.
