# Cross-Encoder Reranker

A two-stage retrieval demo: a cheap bi-encoder retrieves a candidate pool, then a from-scratch cross-encoder reads every `(query, document)` pair jointly and returns the top-k. The cross-encoder is slower per pair and cannot scale to a corpus, but on a small candidate pool it pays for itself by resolving documents that the bi-encoder scores almost identically.

The implementation is offline and deterministic. The 22-document fixture is authored for the demo, the bi-encoder is a hashed bag-of-words proxy for a learned embedding model, and the cross-encoder is a 43,426-parameter NumPy transformer trained from scratch. Every number below was measured locally on that fixture; see [Measured results](#measured-results). Source specification: [Cross-Encoder Reranker](https://aiengineeringfromscratch.com/learn/capstone-projects/reranker-cross-encoder).

## Architecture

```mermaid
flowchart LR
  Q[Query] --> B[Bi-encoder retriever]
  C[22-document corpus] --> B
  B --> N[Top-N candidates]
  Q --> X[Cross-encoder]
  N --> X
  X --> K[Top-K reranked]
  X -. (query, doc_id) cache .-> M[(ScoreCache)]
```

The cross-encoder packs the pair into one sequence and scores it with a single scalar:

```
[CLS] query tokens [SEP] document tokens [SEP]
  -> token + position + segment embeddings
  -> layer norm -> 4-head self-attention -> residual
  -> layer norm -> GELU feed-forward -> residual
  -> mean pools (sequence, query, document)
  -> linear head + a learned lexical-cosine prior
  -> one relevance score
```

Both sides attend to each other in the same block. There is no independently cached document embedding, which is what makes the model a cross-encoder rather than a bi-encoder.

| Path | Responsibility |
|---|---|
| `code/main.py` | Demo, JSON output, candidate-budget sweep, CLI |
| `code/rerank/model.py` | One-block transformer, explicit NumPy forward/backward, batching |
| `code/rerank/tokenization.py` | `[CLS] query [SEP] document [SEP]` packing, deterministic hashed ids |
| `code/rerank/training.py` | Listwise cross-entropy, Adam, gradient clipping |
| `code/rerank/pipeline.py` | `Reranker.rerank`, `Reranker.pipeline`, scorer protocol, score cache |
| `code/rerank/retrieval.py` | Deterministic hashed bi-encoder and exhaustive cosine search |
| `code/rerank/corpus.py` | Authored corpus, held-out query suite, training triples |
| `code/rerank/evaluation.py` | Top-1, recall@k, MRR@k, nDCG@k, per-category metrics |
| `code/rerank/provider.py` | Optional Hugging Face TEI `/rerank` adapter |
| `tests/` | 48 offline tests: math, gradients, training, pipeline, provider, data split |

## Quickstart

Requires Python 3.14 and `uv`.

```bash
cd 66-reranker-cross-encoder
./verify.sh
.venv/bin/python code/main.py
.venv/bin/python code/main.py --sweep
.venv/bin/python code/main.py --json
```

`verify.sh` creates an ignored `.venv`, installs pinned `numpy==2.5.5`, `pytest==9.2.0`, and `mypy==2.4.1`, runs the tests, type-checks `code/` under strict mypy, and smoke-runs the demo, sweep, and JSON output. It is safe to run twice. If NumPy 2.5.5 is already installed for the system interpreter, `python3 code/main.py` works without the venv.

## What Runs Offline

Everything that produces the measured tables runs offline:

- the authored corpus and held-out query suite;
- the deterministic hashed bi-encoder and cosine search;
- pair packing and hashed token ids;
- the from-scratch cross-encoder, its manual backward pass, and training;
- batched reranking, the score cache, and the two-stage pipeline;
- all metrics, the demo, JSON mode, and the N sweep;
- 48 tests with no network calls and no secrets.

The TEI adapter is the only network path. The tests import it, but every request goes through an injected fake `post` function; no test opens a socket.

## Measured Results

Measured with `./verify.sh` and `python code/main.py --sweep` on the local Linux x86-64 machine. Latencies are median wall-clock times over 12 held-out queries, using Python 3.14 and NumPy 2.5.5 on CPU. They are not p95s and not GPU numbers.

### Two-stage quality at the default budgets

`top_n=20`, `top_k=5`, one training epoch, seed 66:

| System | Top-1 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Bi-encoder retrieval, reordered by its own score | 0.667 | 0.833 | 0.715 | 0.744 |
| Cross-encoder rerank | **0.833** | **1.000** | **0.889** | **0.917** |

The bi-encoder's recall@20 is 1.000, so the gold document is always in the candidate pool; reranking changes the order, not the pool. Two queries still miss top-1: a paraphrase ("pick up an interrupted transfer where it stopped") and an ambiguous paraphrase ("resume a large upload that was interrupted"), both moved to rank 3. Those regressions are real and are not hidden: the demo prints the first one alongside the promotions.

### Candidate-budget sweep

This is the measurement the lesson asks for. `N` is the number of pairs scored per query; `K=5`.

| N | Stage-1 recall@N | Stage-1 top-1@K | Rerank top-1 | Rerank recall@K | MRR@K | nDCG@K | Retrieve ms | Rerank ms | Pairs scored |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.833 | 0.667 | 0.750 | 0.833 | 0.778 | 0.792 | 0.094 | 1.701 | 5.0 |
| 8 | 0.917 | 0.667 | 0.833 | 0.917 | 0.861 | 0.875 | 0.117 | 2.990 | 8.0 |
| 10 | 1.000 | 0.667 | **0.917** | 1.000 | **0.944** | **0.958** | 0.126 | 3.814 | 10.0 |
| 12 | 1.000 | 0.667 | **0.917** | 1.000 | **0.944** | **0.958** | 0.114 | 4.723 | 12.0 |
| 15 | 1.000 | 0.667 | 0.833 | 1.000 | 0.903 | 0.928 | 0.113 | 6.340 | 15.0 |
| 20 | 1.000 | 0.667 | 0.833 | 1.000 | 0.889 | 0.917 | 0.125 | 9.111 | 20.0 |
| 22 | 1.000 | 0.667 | 0.833 | 1.000 | 0.889 | 0.917 | 0.130 | 9.997 | 22.0 |

Quality metrics are deterministic for the pinned seed. Wall-clock timings vary by roughly 10–20% between runs; the table is one local run, not a confidence interval.

Reading the curve:

- `N=5` has no new candidates to add, only reordering. It still improves top-1 over the bi-encoder, but the set is capped at recall@5 = 0.833.
- The knee is `N=10–12`: recall@N reaches 1.000 and top-1 peaks at 0.917. Rerank time grows roughly linearly with N.
- Past the knee, extra candidates give the toy model more chances to promote a lexical near-neighbour over the gold document; top-1 falls back to 0.833. On this fixture, paying for 20 or 22 pairs buys nothing over 12.
- The sweep tops out at 22 because the corpus has 22 documents. A real 50–100 candidate sweep needs a larger corpus.

### Model and training facts

- 43,426 float64 parameters; about 340 KiB of parameter storage, versus 88 MiB for a 22M-parameter float32 production cross-encoder.
- 63 training queries / 234 labeled pairs; 12 held-out eval queries.
- Positive training pairs average score 0.577 versus -0.170 for negatives (in-sample separation of 0.747). This is a fit check, not a generalization metric.
- One epoch is one listwise pass over each query group. `--epochs` exists for the ten-epoch exercise; the default remains one.
- The demo's three queries at `N=20` show two promotions (`#3 -> #1`, `#4 -> #1`) and one regression (`#1 -> #3`).

## Design Decisions

**Two stages, not one.** The bi-encoder is the only affordable way to rank 22 documents (and, at production scale, millions), but it cannot compare query and document tokens. The cross-encoder is the opposite. Retrieving `N` and reranking to `K` keeps the expensive model's work bounded. This is the standard retrieve-and-rerank pattern described by the Sentence Transformers documentation and the BERT passage-reranking paper.

**NumPy instead of `torch.nn.Module`.** The specification sketches a small `torch.nn.Module`. This implementation keeps the same architecture in NumPy with an explicit forward and backward pass so that `verify.sh` installs one pinned runtime dependency (NumPy) instead of a ~1 GiB torch stack, runs on CPU in under a second, and exposes the attention and gradient math directly. The trade-off is that there is no autograd, no GPU path, and no drop-in pretrained checkpoint; `CrossEncoder` is the class the rest of the pipeline uses, and the math is tested against finite differences. A torch port would not change the pipeline or metrics.

**Deterministic hashed tokenizer.** There is no vocabulary file and no tokenizer download. `tokenize_pair` splits identifiers, camelCase, snake_case, dots, and dashes, applies a small stemmer to common inflections, and hashes tokens into a 1,024-row embedding table with BLAKE2b. This makes the fixture reproducible and keeps the model small. It also means unseen words get arbitrary embeddings; the model has no pretrained semantics.

**One explicit lexical prior in the head.** A randomly initialized one-block transformer trained on 63 queries cannot learn word meaning from scratch. The head therefore includes a learned cosine between mean query and document token embeddings in addition to the transformer's pooled features. It is still one scalar per pair and still trained end-to-end, but it gives the toy a lexical signal. This is the main reason the model works at all on the fixture; the README does not present it as a pretrained cross-encoder.

**Held-out queries, with a leak filter.** Training and evaluation queries are disjoint, and `tests/test_corpus.py` enforces that no training query shares 45% or more of its tokens with any evaluation query (token Jaccard). Six authored training queries that violated that threshold were removed. This is stricter than "no exact duplicate", but it is still an in-domain split: both sets talk about uploads, so the metrics measure in-domain reranking, not zero-shot generalization.

**Batch the pool.** `CrossEncoder._batch_encode` packs all N candidates into one padded tensor and calls `forward` once. The rerank latency in the table is for one batched pass, not N Python-level forward calls. The pipeline always packs the query first; swapping query and document changes the score, and `test_query_first_order_changes_the_score` covers that asymmetry.

**Cache by `(query, doc_id)`.** `ScoreCache` avoids rescoring a stable corpus for a repeated query and reports hits, misses, and pairs actually scored. The fixture corpus is immutable; a real deployment must invalidate on document change.

**Pin the pair, sweep N.** The bi-encoder, cross-encoder, and N are one configuration. Changing any of them invalidates the evaluation. The sweep is the tool for choosing N against a latency budget, not a constant copied from another corpus.

## Optional Real-Provider / GPU Mode

The local model is the offline demo. To run the same pipeline against a real cross-encoder, serve a sequence-classification reranker with [Hugging Face Text Embeddings Inference](https://huggingface.co/docs/text-embeddings-inference) and point the adapter at it:

```bash
# On a GPU host; the image and model are not downloaded by verify.sh.
docker run --gpus all -p 8089:80 \
  ghcr.io/huggingface/text-embeddings-inference:latest \
  --model-id BAAI/bge-reranker-v2-m3

export RERANK_BASE_URL=http://localhost:8089
# export RERANK_API_KEY=...   only if the endpoint requires it
.venv/bin/python code/main.py --provider tei --top-n 20 --top-k 5
```

`TeiReranker` POSTs `{"query", "texts", "truncate": true, "raw_scores": true}` to `/rerank`, validates that every input index is present exactly once, and restores the response to input order before the pipeline sorts it. `BAAI/bge-reranker-v2-m3` is a 568M-parameter multilingual cross-encoder; the model card describes raw scores and optional sigmoid normalization. No real-provider quality or latency number is claimed here because the endpoint was not run in this environment. The adapter's parsing and error paths are tested with an injected fake transport, not a live server.

## Limitations

- **Toy model, not a production ranker.** 43k parameters, random initialization, one block, mean pooling, no pretrained language knowledge. The lexical prior does much of the work. Do not compare the 0.917 to a 22M or 568M checkpoint.
- **Deterministic hashing has collisions.** The 1,024-entry table maps arbitrary tokens into 1,024 ids. Collisions are possible and are not mitigated; a larger vocabulary or a learned byte-level tokenizer would reduce them.
- **Small, in-domain fixture.** 22 documents and 12 evaluation queries. The split is leak-filtered, but both sides share the uploads domain. A single seed is used; no confidence interval or multi-seed variance is reported.
- **N is capped by corpus size.** The sweep stops at 22; it cannot show a 50–100 candidate curve or a production latency budget.
- **Timings are local medians.** Python/NumPy float64 on one CPU, 12 queries, no warm-up control beyond process start, no p95, no GPU. They show the shape of the latency-quality trade-off, not a service SLO.
- **The bi-encoder is a proxy.** It is a deterministic hashed bag-of-words embedder, not the hybrid BM25+dense retriever from the previous lesson and not a learned sentence encoder. The module is independently runnable and does not import sibling modules.
- **Provider mode is untested against a live server.** The request/response contract and error handling are unit-tested with a fake transport. A real deployment also needs model-server memory planning: a 22M float32 cross-encoder is about 88 MiB of weights before activations and batching.
- **No confidence threshold or out-of-domain detector.** The production pattern of logging the rank-1 score and surfacing low-confidence queries is described in the spec but not implemented.
- **Exercises 1–2 only.** The N sweep and `--epochs` cover the first two exercises. The CLS-head and second binary-head variants (exercises 3–4) and the lesson-65 integration (exercise 5) are out of scope for this standalone module.

## References

1. Rodrigo Nogueira and Kyunghyun Cho. "Passage Re-ranking with BERT." arXiv:1901.04085, 2019. <https://arxiv.org/abs/1901.04085> — the canonical cross-encoder passage reranker and the two-stage motivation.
2. Nils Reimers and Iryna Gurevych. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." arXiv:1908.10084, 2019. <https://arxiv.org/abs/1908.10084> — the cost argument for independent bi-encoder embeddings versus joint pair scoring.
3. Sentence Transformers. "Usage — Cross Encoder." <https://sbert.net/docs/cross_encoder/usage/usage.html> — pair inputs, one score per pair, and why cross-encoders are used to rerank top-k candidates.
4. Sentence Transformers. "Retrieve & Re-Rank." <https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html> — the retrieve-N-then-rerank pipeline and the role of the first-stage candidate set.
5. BAAI. "BAAI/bge-reranker-v2-m3 model card." <https://huggingface.co/BAAI/bge-reranker-v2-m3> — a 568M-parameter production cross-encoder, raw-score output, and the TEI deployment path used by the optional adapter.

## License

MIT. See [LICENSE](LICENSE).
