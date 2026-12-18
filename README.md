# RAG Retrieval Benchmark

[Chinese Documentation](README.zh-CN.md) | [Benchmark Report](docs/BENCHMARK_REPORT.md) | [Upstream Documentation](README.upstream.md)

An independent experimental benchmark for evaluating retrieval strategies in Retrieval-Augmented Generation (RAG) systems.

This project extends the original `chunking_evaluation` framework with DashScope embeddings, Milvus vector search, BM25, reciprocal rank fusion, and semantic reranking.

## Overview

The project evaluates the major components of a RAG retrieval pipeline:

- Fixed-length, recursive, and semantic chunking
- Embedding generation and persistent SQLite caching
- FLAT, IVF_FLAT, and HNSW vector indexes
- COSINE, IP, and L2 similarity metrics
- BM25 sparse retrieval
- Dense and sparse hybrid retrieval
- Reciprocal Rank Fusion (RRF)
- Semantic reranking with Qwen

## Benchmark Results

The experiments use 472 questions across five corpora containing 328,208 source tokens.

| Retrieval Strategy | Recall | Precision | IoU | Mean Latency |
|---|---:|---:|---:|---:|
| Dense Retrieval | 92.6134% | 3.7702% | 3.7666% | 7.764 ms |
| BM25 | 92.2122% | 3.5399% | 3.5362% | 7.491 ms |
| Hybrid + RRF | 95.7327% | 3.7923% | 3.7890% | 15.217 ms |
| Hybrid + RRF + Rerank | 96.9418% | 3.7734% | 3.7700% | ~156.24 ms |

The final retrieval pipeline improves answer-span recall by 4.3284 percentage points over the dense baseline while keeping the final output at five chunks.

The reranking pipeline latency is estimated from the sum of previously measured retrieval latency and reranking API latency. Query embedding API latency is excluded.

These metrics measure retrieved answer text spans, not final LLM answer accuracy.

See the [complete benchmark report](docs/BENCHMARK_REPORT.md) for detailed results.

## Retrieval Architecture

```mermaid
flowchart TD
    A[Source Documents] --> B[Recursive Chunking]
    B --> C[Qwen Embedding]
    B --> D[Text Analyzer]
    C --> E[Milvus HNSW Index]
    D --> F[BM25 Inverted Index]
    Q[User Query] --> G[Query Embedding]
    Q --> F
    G --> E
    E --> H[Dense Top 5]
    F --> I[BM25 Top 5]
    H --> J[Candidate Union and RRF]
    I --> J
    J --> K[Qwen Reranker]
    K --> L[Final Top 5 Chunks]
    J --> M[RRF-only Top 5]
```

## Selected Configuration

| Component | Configuration |
|---|---|
| Chunker | RecursiveTokenChunker |
| Chunk size | 400 tokens |
| Overlap | 0 |
| Number of chunks | 1187 |
| Embedding model | qwen3.7-text-embedding |
| Vector dimension | 1024 |
| Dense index | HNSW |
| HNSW M | 16 |
| efConstruction | 100 |
| Search ef | 50 |
| Dense metric | COSINE |
| Sparse index | SPARSE_INVERTED_INDEX |
| Sparse metric | BM25 |
| BM25 analyzer | standard |
| BM25 k1 | 1.2 |
| BM25 b | 0.75 |
| RRF k | 60 |
| Dense and BM25 candidates | 5 + 5 |
| Reranker | qwen3.7-text-rerank |
| Final Top-K | 5 |

## Repository Structure

```text
rag-retrieval-benchmark/
├── chunking_evaluation/
├── infrastructure/
│   └── milvus/
│       └── docker-compose.yml
├── experiment_results/
├── experiment_cache/           # Local only, generated at runtime
├── docs/
│   └── BENCHMARK_REPORT.md
├── dashscope_embedding.py
├── cached_embedding.py
├── run_fixed_benchmark.py
├── run_recursive_benchmark.py
├── run_cluster_benchmark.py
├── run_split_speed.py
├── run_speed_benchmark.py
├── run_milvus_index_benchmark.py
├── run_milvus_metric_benchmark.py
├── run_milvus_bm25_benchmark.py
├── run_milvus_rrf_benchmark.py
├── run_rerank_benchmark.py
├── .env.example
├── requirements.txt
├── README.md
├── README.zh-CN.md
└── LICENSE
```

## Getting Started

### 1. Clone the repository

```powershell
git clone https://github.com/Aurora667/rag-retrieval-benchmark.git
cd rag-retrieval-benchmark
```

### 2. Install dependencies

The experiments were developed using Python 3.11.18 and Windows PowerShell.

```powershell
conda create -n rag-benchmark python=3.11 -y
conda activate rag-benchmark

python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

The dependency list is based on the original working environment. Installation in a completely fresh environment has not yet been independently verified.

### 3. Configure model APIs

```powershell
Copy-Item .env.example .env
```

Fill in the following environment variables using your own provider credentials and supported endpoints:

```dotenv
DASHSCOPE_API_KEY=
DASHSCOPE_BASE_URL=
DASHSCOPE_EMBEDDING_MODEL=qwen3.7-text-embedding
DASHSCOPE_RERANK_MODEL=qwen3.7-text-rerank
DASHSCOPE_RERANK_URL=
```

Never commit `.env` or API credentials.

Embedding and reranking requests may incur API charges.

### 4. Start Milvus

Docker and Docker Compose are required.

```powershell
docker compose -p rag-benchmark -f infrastructure/milvus/docker-compose.yml up -d

docker compose -p rag-benchmark -f infrastructure/milvus/docker-compose.yml ps
```

Milvus endpoint:

```text
http://127.0.0.1:19530
```

Web UI:

```text
http://127.0.0.1:19091/webui/
```

The Compose configuration uses local development credentials and localhost-bound service ports. It is not a hardened production deployment.

Do not start another Milvus instance using the same host ports.

## Reproduce the Experiments

### Quick path: selected retrieval pipeline

First generate the required R03 document and question embeddings:

```powershell
python -u run_recursive_benchmark.py --config R03
```

Then build and evaluate dense and sparse Milvus collections:

```powershell
python -u run_milvus_bm25_benchmark.py
```

Read the BM25 benchmark run ID printed in the output.

```powershell
$env:BENCHMARK_BM25_RUN_ID = "YOUR_BM25_RUN_ID"
python -u run_milvus_rrf_benchmark.py
```

Read the RRF benchmark run ID printed in the output.

```powershell
$env:BENCHMARK_RRF_RUN_ID = "YOUR_RRF_RUN_ID"
python -u run_rerank_benchmark.py --limit 3
python -u run_rerank_benchmark.py
```

The first reranking command is a three-question smoke test. Successful responses are cached and reused by the complete run.

The recorded default run IDs refer to the original experiments. Use the newly generated IDs when reproducing the pipeline with new Milvus collections.

### Full chunking experiments

```powershell
python -u run_fixed_benchmark.py --config all
python -u run_recursive_benchmark.py --config all
python -u run_cluster_benchmark.py --config C01
```

### Chunking and retrieval speed

```powershell
python -u run_split_speed.py
python -u run_speed_benchmark.py
```

The retrieval speed benchmark requires the relevant embedding caches from the chunking experiments.

### Milvus index and metric experiments

After generating the R03 embedding cache:

```powershell
python -u run_milvus_index_benchmark.py
python -u run_milvus_metric_benchmark.py
```

### Local caches

The project stores locally generated embeddings and reranking responses in:

```text
experiment_cache/embeddings.sqlite3
experiment_cache/rerank.sqlite3
```

These files are excluded from Git. A fresh clone must generate the required cache entries before running cache-only experiments.

Keep the embedding model, endpoint and vector dimension consistent when reproducing a run.

## Evaluation Methodology

The inherited evaluation framework uses reference character spans in the original source documents.

- Recall: the fraction of reference answer text covered by retrieved chunks.
- Precision: the fraction of retrieved text that overlaps reference answer spans.
- IoU: the intersection-over-union-style score implemented by the inherited evaluator.
- ANN Recall: overlap with exact nearest-neighbor results, distinct from answer-span recall.
- QPS: batch query throughput.
- P95 latency: the 95th percentile of measured single-query latency.

All reported retrieval quality metrics are averaged across questions.

## Limitations

- The dataset is relatively small: 1187 chunks in the selected Milvus experiments.
- Parameters were selected and evaluated using the same 472 questions.
- No independent held-out test set was used.
- Latency measurements depend on hardware, deployment, caching and network conditions.
- Dense retrieval latency excludes external query embedding time.
- The final pipeline has not been measured end to end with LLM answer generation.
- Not all chunking strategies provided by the upstream project were evaluated.
- The independent Docker configuration passed configuration validation but has not yet been tested in a fresh deployment.

## Acknowledgements

This project builds upon the original chunking evaluation framework:

- https://github.com/brandonstarxel/chunking_evaluation
- Brandon Smith and Anton Troynikov, Evaluating Chunking Strategies for Retrieval, Chroma, 2024.
- https://research.trychroma.com/evaluating-chunking

The upstream source version used for these experiments is commit `e708410`.

The original MIT license and copyright notice are preserved.

The additional Milvus benchmarks, caching, model API integration, hybrid retrieval and reranking experiments are maintained in this repository.

## License

See [LICENSE](LICENSE) for the original software license.

Third-party benchmark corpora and other data may be subject to their respective licensing and usage terms.
