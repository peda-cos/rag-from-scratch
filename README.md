# RAG From Scratch

A collection of 6 tested projects built from scratch, one module per capstone lesson.

Each module has its own `README.md`, `verify.sh`, tests, and a deterministic offline demo.

## Modules

| # | Module | What it demonstrates | Verify |
|---:|---|---|---|
| 64 | [Chunking Strategies, Compared](64-chunking-strategies-advanced/) | Chunking decides what your retriever can ever surface. Get the boundaries wrong and no embedding model, no reranker, no LLM can repair the damage downstream. | `cd 64-chunking-strategies-advanced && ./verify.sh` |
| 65 | [Hybrid Retrieval with BM25 and Dense Embeddings](65-hybrid-retrieval-bm25-dense/) | Lexical and semantic retrieval fail on opposite query distributions. Hybrid retrieval with reciprocal rank fusion does not interpolate, it votes - and the vote wins on every query class. | `cd 65-hybrid-retrieval-bm25-dense && ./verify.sh` |
| 66 | [Cross-Encoder Reranker](66-reranker-cross-encoder/) | A bi-encoder embeds query and document independently. A cross-encoder concatenates them and reads both at once. The cross-encoder is the smartest reader and the slowest. Used as a second stage on the bi-encoder's top-k, it pays for itself. | `cd 66-reranker-cross-encoder && ./verify.sh` |
| 67 | [Query Rewriting: HyDE, Multi-Query, and Decomposition](67-query-rewriting-hyde/) | The query the user types is not the query your retriever wants. Rewriting bridges the gap before retrieval, so the index sees something closer to what the answer looks like. | `cd 67-query-rewriting-hyde && ./verify.sh` |
| 68 | [RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance](68-rag-eval-precision-recall/) | If you cannot grade your retrieval and your answer at the same time, you cannot ship the system. The two are not the same metric and the same prompt fails on different axes. | `cd 68-rag-eval-precision-recall && ./verify.sh` |
| 69 | [End-to-End RAG System](69-end-to-end-rag-system/) | Six lessons of components. One pipeline. One eval loop. One self-terminating demo. This is the system you ship. | `cd 69-end-to-end-rag-system && ./verify.sh` |

## Requirements

- Python 3.12+ and `uv` for Python modules
- Node 22+ / Bun 1.4 for TypeScript modules
- No API keys, GPU, or network needed for the test suites

## Verify all

```bash
make verify
```

## References

- Capstone source: https://github.com/rohitg00/ai-engineering-from-scratch/tree/main/phases/19-capstone-projects
