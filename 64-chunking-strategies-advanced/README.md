# Chunking Strategies, Compared

Chunking decides what a retriever can ever surface. If the abort threshold is cut away from the sentence that explains it, no embedding model, reranker, or LLM can repair the missing context downstream. This module implements five chunkers side by side, indexes their output with a deterministic dense index, and measures recall@k against exact gold answer spans.

The comparison is deliberately offline: a hash-based embedding stands in for a learned model, fixtures are small and authored, and every reported number comes from this repository. The mechanics are real; the embedding is a lexical proxy, not a semantic model.

## Architecture

```mermaid
flowchart LR
  D[Documents + gold spans] --> C[Five chunkers]
  C --> K[Chunks with character offsets]
  K --> E[Hash or provider embedding]
  E --> I[DenseIndex]
  Q[Queries] --> I
  I --> H[Top-k hits]
  H --> V[Overlap with gold span, same document]
  V --> R[Recall@k]
  K --> G[Length and boundary diagnostics]
```

A chunk is a half-open source slice `[start, end)` plus its strategy, document id, and optional heading context. All strategies return source offsets, so recall is measured against a character span rather than a re-tokenized string. `DenseIndex` embeds `chunk.index_text` (heading context plus body when present) and ranks by cosine similarity. For each query, recall@k is 1 when any top-k chunk from the same document intersects the gold span and 0 otherwise; the reported value is the mean over queries. This is the spec's any-overlap definition, so it ignores precision, redundancy, and chunk size; diagnostics report those separately.

| Path | Responsibility |
|---|---|
| `code/main.py` | CLI, fixed strategy parameters, tables, JSON output |
| `code/chunking/strategies.py` | Five chunkers, sentence segmentation, source offsets |
| `code/chunking/embedding.py` | Deterministic hash embedding and cosine |
| `code/chunking/index.py` | Exhaustive dense index over chunks |
| `code/chunking/corpus.py` | Prose, markdown, and mixed fixtures with gold spans |
| `code/chunking/evaluation.py` | Recall@k and document-local overlap rule |
| `code/chunking/diagnostics.py` | Length distribution and boundary-failure counts |
| `code/chunking/provider.py` | Optional OpenAI-compatible embedding adapter |
| `tests/` | 21 offline tests covering strategies, retrieval, recall, diagnostics, CLI |

## Quickstart

Requires Python 3.14 and `uv`.

```bash
cd 64-chunking-strategies-advanced
./verify.sh
python3 code/main.py
python3 code/main.py --json
```

`verify.sh` creates an ignored `.venv`, installs pinned `pytest==9.2.0` and `mypy==2.4.1`, runs the tests, type-checks `code/` under strict mypy settings, and smoke-runs the demo. It is safe to run twice. The demo itself uses only the standard library, so `python3 code/main.py` works without installing anything.

## What Runs Offline

Everything that produces the tables below runs offline:

- all five chunkers and the sentence splitter;
- the deterministic hash embedder and `DenseIndex`;
- the gold-labeled fixture corpora;
- recall@k evaluation and diagnostics;
- the test suite and the CLI.

Tests make no network calls. There are no secrets, no downloaded models, and no global installs.

## Optional Real-Provider Mode

The local core uses the hash embedder. To measure the semantic chunker with a real embedding provider, set an OpenAI-compatible endpoint and select `--embedder openai`:

```bash
export EMBEDDING_API_KEY=...        # or OPENAI_API_KEY
export EMBEDDING_BASE_URL=https://api.openai.com/v1
export EMBEDDING_MODEL=text-embedding-3-small
python3 code/main.py --embedder openai --semantic-threshold 0.6
```

The adapter sends one input per request, reads `data[0].embedding`, and never logs the key. The `0.6` threshold is the spec's guidance for learned embeddings; the hash embedder needs a much lower threshold because its cosine values are sparse. Real-provider numbers are intentionally absent from this README: no key was available, and inventing them would defeat the comparison. The adapter is the seam for reproducing the exercise.

## Measured Results

Measured locally with Python 3.14.10, hash embedder dimension 512, on the committed fixture corpus. The corpus is synthetic and small: 27 queries over 10 documents. These numbers are not a general benchmark.

Parameters: fixed window `size=500, overlap=100`; sentence `target=500`; recursive split `target=800` with separators `("\n\n", "\n", ". ", "? ", "! ", " ")`; semantic `threshold=0.12, max_chars=800`; structural markdown `target=800`.

### Prose fixture (3 documents, 9 queries)

| Strategy | R@1 | R@3 | R@5 | Chunks | Mean chars | Max chars | Fragment starts | Fragment ends | Mid-token cuts | Header-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_window | 0.89 | 1.00 | 1.00 | 16 | 467 | 500 | 9 | 11 | 18 | 0 |
| sentence | 0.67 | 1.00 | 1.00 | 15 | 410 | 492 | 0 | 0 | 0 | 0 |
| recursive_split | 1.00 | 1.00 | 1.00 | 9 | 685 | 769 | 0 | 6 | 0 | 0 |
| semantic | 1.00 | 1.00 | 1.00 | 41 | 149 | 674 | 0 | 0 | 0 | 0 |
| structural_markdown | 1.00 | 1.00 | 1.00 | 9 | 685 | 769 | 0 | 6 | 0 | 0 |

### Markdown fixture (5 documents, 10 queries)

| Strategy | R@1 | R@3 | R@5 | Chunks | Mean chars | Max chars | Fragment starts | Fragment ends | Mid-token cuts | Header-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_window | 0.90 | 1.00 | 1.00 | 18 | 437 | 500 | 11 | 8 | 10 | 0 |
| sentence | 0.90 | 1.00 | 1.00 | 15 | 437 | 498 | 0 | 0 | 0 | 0 |
| recursive_split | 0.80 | 1.00 | 1.00 | 12 | 548 | 787 | 0 | 7 | 0 | 0 |
| semantic | 0.90 | 1.00 | 1.00 | 72 | 90 | 282 | 0 | 0 | 0 | 12 |
| structural_markdown | 1.00 | 1.00 | 1.00 | 30 | 217 | 293 | 0 | 0 | 0 | 0 |

### Mixed fixture (2 documents, 8 queries)

| Strategy | R@1 | R@3 | R@5 | Chunks | Mean chars | Max chars | Fragment starts | Fragment ends | Mid-token cuts | Header-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_window | 1.00 | 1.00 | 1.00 | 8 | 467 | 500 | 5 | 5 | 8 | 0 |
| sentence | 1.00 | 1.00 | 1.00 | 8 | 391 | 455 | 0 | 0 | 0 | 0 |
| recursive_split | 1.00 | 1.00 | 1.00 | 5 | 627 | 771 | 0 | 3 | 0 | 0 |
| semantic | 1.00 | 1.00 | 1.00 | 27 | 115 | 509 | 0 | 0 | 0 | 2 |
| structural_markdown | 0.88 | 1.00 | 1.00 | 9 | 347 | 771 | 0 | 1 | 0 | 0 |

### Aggregate (query-weighted)

| Strategy | R@1 | R@3 | R@5 | Chunks | Mean chars | Max chars | Fragment starts | Fragment ends | Mid-token cuts | Header-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_window | 0.93 | 1.00 | 1.00 | 42 | 454 | 500 | 25 | 24 | 36 | 0 |
| sentence | 0.85 | 1.00 | 1.00 | 38 | 417 | 498 | 0 | 0 | 0 | 0 |
| recursive_split | 0.93 | 1.00 | 1.00 | 26 | 610 | 787 | 0 | 16 | 0 | 0 |
| semantic | 0.96 | 1.00 | 1.00 | 140 | 112 | 674 | 0 | 0 | 0 | 14 |
| structural_markdown | 0.96 | 1.00 | 1.00 | 48 | 329 | 771 | 0 | 7 | 0 | 0 |

R@3 and R@5 saturate on this fixture: every query finds some overlapping chunk within the top three for every strategy. R@1 is the discriminating column; at R@3 semantic and sentence also tie at 1.00, so the semantic advantage is only visible at R@1. The expected story is visible there:

| Fixture | Spec hypothesis | Measured at R@1 |
|---|---|---|
| prose | semantic wins | semantic 1.00, tied with recursive 1.00; sentence 0.67 |
| markdown | structural wins, sentence loses | structural 1.00; sentence and fixed 0.90; recursive 0.80 |
| mixed | recursive adapts | recursive 1.00, tied with fixed, sentence, and semantic; structural 0.88 |

The prose result is a tie, not a clean semantic win. The hash embedder is a lexical proxy, so semantic clustering is mostly finding lexical topic shifts; it still beats sentence packing on this fixture but does not separate from recursive splitting. The markdown result matches the hypothesis. The mixed result matches "recursive holds its own"; structural markdown is the only strategy below 1.00 there because its headerless memo falls back to recursive splitting while its structured document is cut into smaller sections.

### The 35% attribution

The spec text says LongRAG measured a "35 percent absolute swing in retrieval recall purely from chunking." That is not what the LongRAG paper reports: it reports long-retrieval-unit gains in EM/F1. The 35% figure appears in Anthropic's contextual-retrieval post as a 35% relative reduction in top-20 retrieval failures (5.7% to 3.7%), not as an absolute recall swing from chunking alone. This README repeats neither claim as a local result; the tables above are the only comparison numbers measured here.

## Failure Modes the Table Does Not Hide

Diagnostics are deliberately blunt proxies, but they expose the mechanisms:

- **Orphan fragments and mid-token cuts.** The fixed window produces 36 mid-token cuts and 25 fragment starts across the aggregate corpus. The prose and markdown fixtures show the effect: a 500-character cut can land inside `abort_threshold_fraction` or in the middle of a sentence. Sentence and recursive chunks have zero mid-token cuts because they cut at whitespace or separators. The fixed window still retrieves many answers because the hash embedder is tolerant of a split token, but the boundary damage is visible in the counts.
- **Header-only chunks.** Structural markdown drops sections whose body is empty; the `### Deprecated Backoff` section is gone, and the table reports zero header-only chunks for it. The semantic chunker reports 14 header-only chunks across the fixtures because it treats a markdown heading as a sentence and can split before the body. That is a real failure mode of applying a sentence-level semantic chunker to structured text.
- **Over-segmentation and semantic drift.** The semantic chunker emits 140 chunks (mean 112 characters), compared with 48 for structural markdown and 26 for recursive split. A threshold calibrated for learned embeddings is too high for this lexical proxy, so many single-sentence chunks appear. Lowering the threshold merges more sentences but can also merge across topics; the 0.12 default was chosen to keep prose R@1 at 1.00, not to minimize chunk count.
- **Dilution from oversized chunks.** Recursive split averages 610 characters and reaches 787; that keeps section context together but dilutes the query signal on the markdown fixture, where R@1 drops to 0.80. Structural chunks average 217 characters and win there.
- **Ties at small k.** Because recall counts any overlap, a large chunk can cover many gold spans. The chunk counts and mean lengths are the counterweight; a strategy that returns one document-sized chunk would score well on recall and badly on efficiency.

## Choosing a Default

The spec's decision table is a useful first pass when there is no time to run the benchmark:

| Property | Value | Default |
|---|---|---|
| Document type | Prose with no structure | Recursive split, target 800 |
| Document type | Markdown / RFC / API docs | Structural markdown |
| Document type | Code | AST-aware splitter (out of scope here) |
| Paragraph length | Long, single topic | Sentence packing, target 500 |
| Paragraph length | Short, mixed topics | Semantic clustering, threshold calibrated to the embedder |

When in doubt, start with recursive split: it is the strongest single-strategy baseline in this run and in Chroma's evaluation. Switch to structural markdown only when headings are reliable; it wins the markdown fixture here. Use semantic clustering only after measuring, because its threshold is embedding-dependent and the NAACL evidence for it is mixed.

## Design Decisions

- **Hash embedding.** Each token is projected three times with signed BLAKE2b hashes into a 512-dimensional vector; term frequency is weighted with `1 + log(tf)`, stopwords are removed, and the vector is L2-normalized. BLAKE2b is used instead of Python's process-randomized `hash()` so the demo is reproducible across runs.
- **Gold spans from needles.** Queries are built with `_query(document, id, question, needle)`, which finds the unique needle and stores its exact offsets. Fixture edits cannot silently desynchronize labels from text; a missing or duplicate needle raises at construction.
- **Sentence segmentation guards.** The splitter skips decimals, common abbreviations, single-letter initials, and closing quotes. Blank-line paragraphs are hard boundaries. This is a heuristic, not a full tokenizer or parser.
- **Recursive split.** It tries double newline, newline, sentence-ending separators, space, then a hard character cut. Oversized pieces recurse with the next separator. Whitespace-only pieces are filtered.
- **Semantic clustering.** Sentence embeddings are compared with the running normalized centroid. A boundary is inserted when cosine drops below the threshold or the next sentence would exceed the hard `max_chars` cap. The threshold is embedding-dependent: `0.12` for the hash proxy, `0.6` suggested for a learned model.
- **Structural markdown.** ATX headings are parsed with source offsets. Chunks run to the next heading, the heading text is part of the chunk, and child sections carry their parent path as `context` for the embedding. Header-only sections are dropped. Sections longer than the target are recursively split. A document without headings falls back to recursive splitting and is labeled `structural_markdown`; that graceful degradation is why structural matches recursive on the prose fixture.
- **Retrieval.** `DenseIndex` is exhaustive rather than approximate; the corpus is small enough that an ANN index would obscure the mechanism. Ties break deterministically by score, document id, start, and strategy.
- **Recall definition.** A hit counts only when it is from the query's document and `chunk.start < gold_end and chunk.end > gold_start`. Any positive overlap counts, matching the spec. Precision, IoU, and token efficiency are not measured.

## Limitations

- **Synthetic and small.** 27 queries over 10 authored documents, with 10 labeled queries on the markdown fixture, cannot establish general chunker rankings. The numbers demonstrate boundary mechanics, not statistical significance.
- **Lexical embedding proxy.** The hash embedder matches shared tokens, not paraphrase or meaning. Semantic-clustering behavior and absolute recall values do not transfer to a learned embedding model. The NAACL 2025 semantic-chunking study found that semantic gains over fixed-size chunking are inconsistent in the first place.
- **Character budgets, not tokens.** `tiktoken` is not used; the token-window exercise is not implemented. A character budget is deterministic and dependency-free but does not match a model's context window.
- **No AST-aware code splitter.** Code appears only as a fenced YAML block inside a markdown fixture. The spec marks AST-aware code chunking as out of scope for this lesson.
- **Recall ignores precision and size.** Any-overlap recall rewards large chunks. Chunk counts, mean/max lengths, and diagnostics are provided so the table is not read as a quality score by itself.
- **Heuristic sentence splitting.** Abbreviations, ellipses, and unusual punctuation can still confuse the state machine. English text only.
- **No reranker or hybrid BM25.** The index is dense only. Production retrieval would fuse lexical and dense candidates and rerank before generation.
- **Structural fallback is not pure structural chunking.** Headerless documents are handled by recursive splitting, and the table labels that output `structural_markdown`. The mixed fixture's 0.88 R@1 reflects this compromise.
- **Semantic threshold sensitivity.** The 0.12 default is calibrated to the hash embedder; changing the embedder changes the chunks. The spec's "stale embeddings" failure mode applies directly.
- **Real-provider mode is untested here.** The adapter exists and is documented, but no API key was available; no real-provider numbers are claimed.

Exercises 1-4 from the spec (token window, injected code blocks, real-embedding delta, per-chunk summaries) are not implemented; the local core and the provider seam cover the main comparison.

## References

1. [Chunking Strategies, Compared — capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/chunking-strategies-advanced)
2. [LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs (arXiv 2406.15319)](https://arxiv.org/abs/2406.15319)
3. [Anthropic, Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
4. [Smith & Troynikov, Evaluating Chunking Strategies for Retrieval, Chroma Technical Report, 2024](https://research.trychroma.com/evaluating-chunking)
5. [Qu, Tu, Bao, Is Semantic Chunking Worth the Computational Cost?, Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.114/)
