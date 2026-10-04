# Hybrid Retrieval with BM25 and Dense Embeddings

Lexical and dense retrieval fail on opposite query distributions. BM25 wins when the query contains an exact identifier that appears verbatim in the corpus; a dense retriever wins when the query shares vocabulary with the right passage but not the high-signal term a keyword index would latch onto. This module builds both retrievers from scratch and merges their ranked lists with weighted reciprocal rank fusion (RRF).

The implementation is offline and deterministic. A 96-dimensional hash embedding stands in for a learned embedding model, and the 14-document corpus is authored for the demo. The retrieval, scoring, fusion, and evaluation mechanics are real; the embedding is a lexical proxy, not a neural semantic model. Every number in this README was measured locally on that fixture. See the [source specification](https://aiengineeringfromscratch.com/learn/capstone-projects/hybrid-retrieval-bm25-dense).

## Architecture

```mermaid
flowchart LR
  Q[Query] --> B[BM25 index]
  Q --> D[Dense index]
  B --> RB[Ranked list: lexical]
  D --> RD[Ranked list: cosine]
  RB --> F[Weighted RRF]
  RD --> F
  F --> T[Top-k with modality provenance]
```

| Path | Responsibility |
|---|---|
| `code/main.py` | Demo tables, JSON payload, RRF/weight/score-fusion sweeps |
| `code/hybrid/tokenization.py` | BM25 compound/subword tokenizer and embedding subword tokenizer |
| `code/hybrid/bm25.py` | Field-weighted inverted index, IDF, tf saturation, length normalization |
| `code/hybrid/embedding.py` | Deterministic signed-hash embedding and cosine |
| `code/hybrid/dense.py` | Flat cosine index with stable doc-id tie-breaking |
| `code/hybrid/fusion.py` | Published RRF plus a min-max score-fusion baseline |
| `code/hybrid/hybrid.py` | Two-modality retriever that records BM25 and dense rank/score per hit |
| `code/hybrid/corpus.py` | Authored documentation fixture and labeled query suite |
| `code/hybrid/evaluation.py` | Top-1, recall@k, MRR@k, nDCG@k, per-category aggregation |
| `code/hybrid/provider.py` | Optional OpenAI-compatible embedding adapter |
| `tests/` | 34 offline tests covering scoring, fusion, metrics, CLI, provider parsing |

## Quickstart

Requires Python 3.14 and `uv`.

```bash
cd 65-hybrid-retrieval-bm25-dense
./verify.sh
python3 code/main.py
python3 code/main.py --json
python3 code/main.py --sweep
```

`verify.sh` creates an ignored `.venv`, installs pinned `pytest==9.2.0` and `mypy==2.4.1`, runs the tests, type-checks `code/` under strict mypy, and smoke-runs the demo and sweep. It is safe to run twice. The demo itself uses only the standard library, so `python3 code/main.py` works without installing anything.

## What Runs Offline

Everything that produces the measured tables below runs offline:

- BM25 indexing and search, including field weighting;
- the deterministic hash embedder and flat dense index;
- weighted RRF and the score-fusion ablation;
- the labeled fixture suite and all metrics;
- the demo, JSON output, and tuning sweeps;
- the test suite, with no network calls and no secrets.

Provider mode is the only network path, and it is never used by the tests.

## BM25

For query terms $t$ and document $d$:

$$
\operatorname{idf}(t)=\ln\left(1+\frac{N-df_t+0.5}{df_t+0.5}\right)
$$

$$
\operatorname{score}(q,d)=\sum_{t\in q} qtf_t\;\operatorname{idf}(t)\;
\frac{tf_{t,d}(k_1+1)}{tf_{t,d}+k_1\left(1-b+b\,\frac{|d|}{\operatorname{avgdl}}\right)}
$$

The smoothed IDF stays positive even when a term appears in more than half the corpus. `k1` controls term-frequency saturation and `b` controls the length penalty. Defaults are `k1=1.5` and `b=0.75`, as specified by the lesson; both are constructor arguments.

Field weighting is applied once during indexing, not per field at scoring time. A token in `symbol` counts 3 times, `title` 2 times, and `body` once; the weighted counts are summed into one term-frequency map, and the document length is the sum of weighted frequencies. That keeps scoring identical to plain BM25 while making a symbol match dominate a body match.

The BM25 tokenizer emits both a compound identifier and its subword parts. For example, `AbortMultipartOnFail` produces `abortmultipartonfail`, `abort`, `multipart`, `on`, and `fail`. The compound token gives exact identifiers high IDF; the parts let a query with only words still match the same document.

## Dense Retrieval

`mock_embed` tokenizes into lowercase subwords, drops English function words, and sums three signed projections per token into a 96-dimensional vector. Each projection is a `blake2b` digest with a different `person` string; the first eight bytes select a dimension and one bit selects the sign. Token weight is `1 + log(count)`, and the result is L2-normalized. Empty or stopword-only text maps to the zero vector.

The subword-only embedding tokenizer deliberately does not emit compound identifier tokens, mirroring BPE-style subword tokenization. This is why exact identifiers are not automatically dense winners. `DenseIndex` is a flat list: it cosine-scores every document and sorts by `(-score, doc_id)`. That is the right choice for 14 documents; production would replace it with HNSW.

## Reciprocal Rank Fusion

For ranked lists $R$ and per-modality weights $w_i$:

$$
\operatorname{RRF}(d)=\sum_{i\in R} \frac{w_i}{k+\operatorname{rank}_i(d)}
$$

Ranks are 1-based. `k=60` and both weights default to `1.0`. A document that appears only in one list receives only that list's contribution; a repeated document inside one list is de-duplicated at its first occurrence and does not consume an extra rank. The fused score is rank-based, so the unbounded BM25 score and the bounded cosine score never have to be calibrated against each other.

`code/hybrid/fusion.py` also exposes `score_fuse`, a min-max normalized linear interpolation baseline used only for comparison. It normalizes each modality's scores to `[0, 1]` and blends them with `alpha`. `HybridRetriever` never uses it.

### Failure modes the demo can hide

- **Out-of-vocabulary terms.** BM25's IDF is corpus-derived, so a term absent from the index contributes no lexical vote. The dense arm still returns cosine candidates for that query, but the hash embedder only sees shared subwords or hash collisions, so those neighbors are not evidence of semantics. RRF de-duplicates by document id, so a chunk cannot vote twice for the same document.
- **Stop-token domination.** BM25 deliberately leaves function words in the index; the smoothed IDF (`+1` inside the logarithm) keeps their contribution tiny instead of using a stoplist. A corpus-specific stoplist would be the alternative, not a requirement here.
- **Identical top-1 across modalities.** When BM25 and dense agree, RRF preserves that top-1 and the fusion looks invisible. That is correct behavior. The suite deliberately includes queries where the two modalities disagree, plus literal queries where they agree, so the fusion effect is observable rather than assumed.

## Demo Output

The three demo queries target the three query classes. Measured ranks on the authored fixture:

| Class | Query | BM25 top-1 | Dense top-1 | Fused top-1 |
|---|---|---|---|---|
| literal | `AbortMultipartOnFail` | `abort-upload` | `failure-playbook` | `abort-upload` |
| paraphrase | `how do we handle cancelled uploads` | `large-files` | `abort-upload` | `abort-upload` |
| ambiguous | `why does an upload URL return 403` | `presign-ttl` | `quota` | `presign-ttl` |

The failure pattern is visible in the full demo:

- The literal query's compound identifier is found by BM25 at rank 1. The dense arm ranks a keyword-heavy `failure-playbook` first and the exact function page second, because the hash embedder sees only subwords.
- The paraphrase query is won by the dense arm at rank 1. BM25 ranks `large-files` first because that page repeats the query's surface tokens, while the gold abort page is rank 2.
- The ambiguous `403` query is won by BM25 at rank 1; the dense arm ranks the quota page first because it shares `upload`, while the URL/403 evidence lives in the presign page. RRF puts the presign page back on top because it is ranked second by dense and first by BM25.

The demo also prints the fused provenance for each hit, for example `abort-upload* (#1/#2)`, so a downstream reranker can see which modality voted for a document and at what rank.

## Measured Results

Measured locally on the 14-document authored fixture with 12 labeled queries (4 literal, 4 paraphrase, 4 ambiguous). This is an in-sample demonstration, not a benchmark. Every gold document appears in the top 5 for every retriever, so recall@5 is 1.000 everywhere; Top-1, MRR@5, and nDCG@5 separate the systems.

| Retriever | Class | Top-1 | MRR@5 | nDCG@5 |
|---|---|---:|---:|---:|
| BM25 | literal | 1.000 | 1.000 | 1.000 |
| BM25 | paraphrase | 0.750 | 0.875 | 0.908 |
| BM25 | ambiguous | 1.000 | 1.000 | 1.000 |
| BM25 | overall | 0.917 | 0.958 | 0.969 |
| Dense | literal | 0.750 | 0.875 | 0.908 |
| Dense | paraphrase | 0.750 | 0.875 | 0.908 |
| Dense | ambiguous | 0.750 | 0.875 | 0.908 |
| Dense | overall | 0.750 | 0.875 | 0.908 |
| Hybrid RRF | literal | 1.000 | 1.000 | 1.000 |
| Hybrid RRF | paraphrase | 1.000 | 1.000 | 1.000 |
| Hybrid RRF | ambiguous | 1.000 | 1.000 | 1.000 |
| Hybrid RRF | overall | 1.000 | 1.000 | 1.000 |
| Score fusion, alpha 0.5 | overall | 0.917 | 0.958 | 0.969 |

The linear score baseline matches BM25's overall profile: BM25's unbounded score dominates the normalized blend on the paraphrase query even when the dense rank is better. Rank-based fusion is scale-free and fixes that query.

### RRF k sweep

| k | Top-1 | MRR@5 | nDCG@5 |
|---:|---:|---:|---:|
| 10 | 1.000 | 1.000 | 1.000 |
| 30 | 1.000 | 1.000 | 1.000 |
| 60 | 1.000 | 1.000 | 1.000 |
| 100 | 1.000 | 1.000 | 1.000 |
| 200 | 1.000 | 1.000 | 1.000 |

The curve is flat on this fixture: with 14 documents, every k from 10 to 200 preserves the same fused top-1. That is an honest limitation of a tiny corpus, not evidence that k does not matter at scale.

### Modality weight grid at k=60

| BM25 weight | Dense weight | Top-1 | MRR@5 | nDCG@5 |
|---:|---:|---:|---:|---:|
| 1.0 | 1.0 | 1.000 | 1.000 | 1.000 |
| 1.2 | 1.0 | 1.000 | 1.000 | 1.000 |
| 1.0 | 1.2 | 1.000 | 1.000 | 1.000 |
| 2.0 | 1.0 | 1.000 | 1.000 | 1.000 |
| 1.0 | 2.0 | 0.917 | 0.958 | 0.969 |

Over-weighting dense at `2.0` loses the literal identifier query: the keyword-heavy playbook outranks the exact symbol page once the dense vote is doubled. The default `1.0/1.0` is the best measured setting on this fixture.

### Linear score fusion

| alpha (BM25 weight) | Top-1 | MRR@5 | nDCG@5 |
|---:|---:|---:|---:|
| 0.25 | 0.917 | 0.958 | 0.969 |
| 0.50 | 0.917 | 0.958 | 0.969 |
| 0.75 | 0.917 | 0.958 | 0.969 |

## Tuning the Knobs

| Knob | Default | Increase when | Decrease when |
|---|---|---|---|
| BM25 `k1` | 1.5 | Terms repeat and frequency should matter more | Documents are short and repetition is noise |
| BM25 `b` | 0.75 | Longer documents say less per word | Document length is unrelated to topic |
| RRF `k` | 60 | Deep candidates should keep voting | Top-1 should dominate |
| BM25 weight | 1.0 | Queries contain literal identifiers | Queries are user-paraphrased |
| Dense weight | 1.0 | Queries are paraphrased | Queries are literal |

Tune against a held-out query set, not this fixture's labels. The CLI exposes `--k1`, `--b`, `--rrf-k`, `--bm25-weight`, and `--dense-weight`; `--sweep` reruns the RRF k, weight-grid, and score-fusion ablations.

## Limitations

- The dense arm is a deterministic hash embedding. It has no synonym or paraphrase knowledge; it only measures shared subwords. The classes in this fixture exercise rank behavior and field weighting, not neural semantics.
- The corpus has 14 documents and 12 labeled queries. Metrics are in-sample and noisy. The flat RRF k sweep shows how little a small fixture can distinguish.
- Dense retrieval is exhaustive cosine over a flat list. There is no HNSW, sharding, or persistence; production would use a vector store.
- BM25 uses the specification's field-weight multiplier trick, not proper BM25F per-field length normalization. It also leaves function words in the lexical index; smoothed IDF suppresses them rather than a stoplist.
- `k1=1.5` follows the lesson's published recommendation rather than a corpus-specific tuning run.
- RRF can tie exactly when two modalities swap the same two ranks. Ties are resolved by `doc_id` ascending everywhere, and the demo reports the raw fused scores rather than hiding the tie.
- Provider mode sends fixture text to a third-party endpoint. It is opt-in and untested against a live service.

## Optional Real Provider

The default `mock` embedder never touches the network. To use an OpenAI-compatible embeddings endpoint:

```bash
export EMBEDDING_API_KEY="your-key"
export EMBEDDING_MODEL="text-embedding-3-small"
# optional: export EMBEDDING_BASE_URL="https://api.openai.com/v1"
python3 code/main.py --embedder provider
```

The adapter posts `{"model": ..., "input": text}` to `/embeddings` and expects `data[0].embedding`. It is used for both indexing and query embedding. `--dim` applies only to the mock embedder; provider dimensions are whatever the model returns. A GPU is not required for this module. To use a local model instead, wrap its encode function as an `Embedder` callable and pass it to `DenseIndex`; the rest of the pipeline is unchanged.

## References

1. G. V. Cormack, C. L. A. Clarke, S. Büttcher. [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf). SIGIR 2009.
2. S. Robertson, S. Walker, S. Jones, M. Hancock-Beaulieu, M. Gatford. [Okapi at TREC-3](https://pages.nist.gov/trec-browser/trec3/proceedings). TREC 1994.
3. Vespa. [The BM25 rank feature](https://docs.vespa.ai/en/ranking/bm25.html).
4. Elastic. [Reciprocal rank fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion).
5. Weaviate. [Hybrid search](https://docs.weaviate.io/weaviate/concepts/search/hybrid-search).
