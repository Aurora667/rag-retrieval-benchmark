import json
import random
import uuid
from pathlib import Path
from time import perf_counter

import numpy as np

from pymilvus import (
    MilvusClient,
    DataType,
    Function,
    FunctionType
)

from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count

from cached_embedding import (
    CachedDashScopeEmbeddingFunction
)


# ============================================================
# 1. Configuration
# ============================================================

URI = "http://127.0.0.1:19530"

DIMENSION = 1024
TOP_K = 5
BATCH_REPEATS = 5

METHODS = ["DENSE", "BM25"]

RUN_ID = uuid.uuid4().hex[:8]

RESULT_DIR = (
    Path("experiment_results")
    / "milvus_bm25"
    / RUN_ID
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

rng = random.Random(42)


# ============================================================
# 2. Prepare R03 documents and questions
# ============================================================

print("Preparing R03 data...")

evaluation = GeneralEvaluation()

chunker = RecursiveTokenChunker(
    chunk_size=400,
    chunk_overlap=0,
    length_function=openai_token_count
)

documents, metadatas = (
    evaluation._get_chunks_and_metadata(chunker)
)

evaluation.questions_df = (
    evaluation.questions_df.sort_index()
)

questions = (
    evaluation.questions_df["question"].tolist()
)

assert len(documents) == 1187
assert len(questions) == 472

print("Chunks:", len(documents))
print("Questions:", len(questions))


# ============================================================
# 3. Load dense vectors from SQLite
# ============================================================

def load_cached_vectors(ef, texts):

    vectors = []

    for text in texts:

        row = ef.conn.execute(
            """
            SELECT vector
            FROM embeddings
            WHERE namespace = ? AND text = ?
            """,
            (ef.namespace, text)
        ).fetchone()

        if row is None:
            raise RuntimeError(
                "Embedding cache miss: " + text[:100]
            )

        vector = np.frombuffer(
            row[0],
            dtype="<f4"
        )

        assert len(vector) == DIMENSION

        vectors.append(vector.tolist())

    return vectors


ef = CachedDashScopeEmbeddingFunction()

try:

    model_name = ef.model

    chunk_vectors = load_cached_vectors(
        ef, documents
    )

    question_vectors = load_cached_vectors(
        ef, questions
    )

finally:

    ef.close()

print("Embedding model:", model_name)
print("Embedding API requests: 0")


# ============================================================
# 4. Prepare common entities
# ============================================================

common_entities = []

for i, (document, metadata) in enumerate(
    zip(documents, metadatas)
):

    common_entities.append({
        "id": i,
        "text": document,
        "corpus_id": str(metadata["corpus_id"]),
        "start_index": int(metadata["start_index"]),
        "end_index": int(metadata["end_index"])
    })


client = MilvusClient(uri=URI)

collections = {}
build_results = {}


# ============================================================
# 5. Build collection schema
# ============================================================

def build_collection(method):

    name = (
        f"ragbench_r03_{method.lower()}_{RUN_ID}"
    )

    print("\n" + "=" * 70)
    print("Method:", method)
    print("Collection:", name)
    print("=" * 70)

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True
    )

    # BM25 requires a text analyzer

    if method == "BM25":

        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=16384,
            enable_analyzer=True,
            analyzer_params={
                "type": "standard"
            }
        )

    else:

        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=16384
        )

    schema.add_field(
        field_name="corpus_id",
        datatype=DataType.VARCHAR,
        max_length=128
    )

    schema.add_field(
        field_name="start_index",
        datatype=DataType.INT64
    )

    schema.add_field(
        field_name="end_index",
        datatype=DataType.INT64
    )

    index_params = client.prepare_index_params()

    # ========================================================
    # Dense retrieval
    # ========================================================

    if method == "DENSE":

        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=DIMENSION
        )

        index_params.add_index(
            field_name="embedding",
            index_name="embedding_index",
            index_type="HNSW",
            metric_type="COSINE",
            params={
                "M": 16,
                "efConstruction": 100
            }
        )

        entities = [
            {
                **entity,
                "embedding": chunk_vectors[i]
            }
            for i, entity in enumerate(common_entities)
        ]

    # ========================================================
    # BM25 retrieval
    # ========================================================

    else:

        schema.add_field(
            field_name="sparse",
            datatype=DataType.SPARSE_FLOAT_VECTOR
        )

        bm25_function = Function(
            name="text_bm25",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25
        )

        schema.add_function(bm25_function)

        index_params.add_index(
            field_name="sparse",
            index_name="embedding_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                "bm25_k1": 1.2,
                "bm25_b": 0.75
            }
        )

        # Only insert raw text and metadata.
        # Milvus generates sparse vectors automatically.

        entities = common_entities

    # Create collection

    client.create_collection(
        collection_name=name,
        schema=schema,
        num_shards=1,
        consistency_level="Strong"
    )

    collections[method] = name

    # Insert and flush

    start = perf_counter()

    client.insert(
        collection_name=name,
        data=entities
    )

    client.flush(collection_name=name)

    insert_seconds = perf_counter() - start

    # Build index

    start = perf_counter()

    client.create_index(
        collection_name=name,
        index_params=index_params,
        sync=True,
        timeout=180
    )

    build_seconds = perf_counter() - start

    index_info = client.describe_index(
        collection_name=name,
        index_name="embedding_index"
    )

    # Load collection

    start = perf_counter()

    client.load_collection(
        collection_name=name
    )

    load_seconds = perf_counter() - start

    build_results[method] = {
        "collection": name,
        "insert_flush_seconds": insert_seconds,
        "index_build_seconds": build_seconds,
        "load_seconds": load_seconds,
        "index_info": index_info
    }

    print("Insert + flush:", insert_seconds)
    print("Index build:", build_seconds)
    print("Load:", load_seconds)
    print("Index information:", index_info)


# ============================================================
# 6. Unified retrieval interface
# ============================================================

def search(method, query_indices):

    if method == "DENSE":

        data = [
            question_vectors[i]
            for i in query_indices
        ]

        field = "embedding"

        search_params = {
            "metric_type": "COSINE",
            "params": {
                "ef": 50
            }
        }

    else:

        # BM25 accepts the original question strings.

        data = [
            questions[i]
            for i in query_indices
        ]

        field = "sparse"

        search_params = {
            "metric_type": "BM25",
            "params": {}
        }

    return client.search(
        collection_name=collections[method],
        anns_field=field,
        data=data,
        search_params=search_params,
        limit=TOP_K,
        output_fields=[
            "text",
            "corpus_id",
            "start_index",
            "end_index"
        ]
    )


# ============================================================
# 7. Evaluate text-span retrieval quality
# ============================================================

def evaluate_hits(hits):

    assert len(hits) == len(questions)

    ids = [
        [int(hit["id"]) for hit in row]
        for row in hits
    ]

    retrieved_metas = [
        [metadatas[i] for i in row]
        for row in ids
    ]

    # BM25 may return fewer than TOP_K results,
    # or no results at all.
    # The original evaluator cannot divide by zero.

    valid_indices = [
        i for i, row in enumerate(retrieved_metas)
        if len(row) > 0
    ]

    full_df = evaluation.questions_df

    iou_scores = np.zeros(len(questions))
    recall_scores = np.zeros(len(questions))
    precision_scores = np.zeros(len(questions))

    if valid_indices:

        try:

            evaluation.questions_df = (
                full_df.iloc[valid_indices]
            )

            iou, recall, precision = (
                evaluation._scores_from_dataset_and_retrievals(
                    [
                        retrieved_metas[i]
                        for i in valid_indices
                    ],
                    [TOP_K] * len(valid_indices)
                )
            )

            iou_scores[valid_indices] = iou
            recall_scores[valid_indices] = recall
            precision_scores[valid_indices] = precision

        finally:

            evaluation.questions_df = full_df

    per_corpus = {}

    for corpus in full_df["corpus_id"].unique():

        mask = (
            full_df["corpus_id"].to_numpy()
            == corpus
        )

        per_corpus[str(corpus)] = {
            "questions": int(np.sum(mask)),
            "recall": float(np.mean(recall_scores[mask])),
            "precision": float(np.mean(precision_scores[mask])),
            "iou": float(np.mean(iou_scores[mask]))
        }

    return {
        "recall": float(np.mean(recall_scores)),
        "precision": float(np.mean(precision_scores)),
        "iou": float(np.mean(iou_scores)),
        "empty_queries": sum(
            len(row) == 0 for row in ids
        ),
        "mean_returned_chunks": float(
            np.mean([len(row) for row in ids])
        ),
        "per_corpus": per_corpus,
        "retrieved_ids": ids,
        "question_recall_scores": recall_scores.tolist(),
        "question_precision_scores": precision_scores.tolist()
    }


# ============================================================
# 8. Run benchmark
# ============================================================

batch_times = {
    method: [] for method in METHODS
}

single_times = {
    method: [] for method in METHODS
}

retrievals = {}

all_indices = list(range(len(questions)))


try:

    # Build indexes

    for method in METHODS:

        build_collection(method)

    # Warmup

    print("\nWarming up...")

    for method in METHODS:

        search(method, all_indices)

    # Batch search speed

    print("\nTesting batch latency...")

    for repeat in range(BATCH_REPEATS):

        order = METHODS.copy()
        rng.shuffle(order)

        print("Round", repeat + 1, order)

        for method in order:

            start = perf_counter()

            result = search(method, all_indices)

            elapsed = perf_counter() - start

            batch_times[method].append(elapsed)

            retrievals[method] = result

    # Single-query search speed

    print("\nTesting single-query latency...")

    for i in all_indices:

        order = METHODS.copy()
        rng.shuffle(order)

        for method in order:

            start = perf_counter()

            search(method, [i])

            elapsed = perf_counter() - start

            single_times[method].append(
                elapsed * 1000
            )

        if (i + 1) % 100 == 0:

            print(
                f"Completed {i + 1}/{len(questions)}"
            )

    # ========================================================
    # 9. Collect results
    # ========================================================

    results = []

    for method in METHODS:

        quality = evaluate_hits(
            retrievals[method]
        )

        batch_seconds = float(
            np.median(batch_times[method])
        )

        row = {
            "method": method,
            "chunker": "R03",
            "total_chunks": len(documents),
            "questions": len(questions),
            "top_k": TOP_K,

            **build_results[method],
            **quality,

            "batch_latency_ms": batch_seconds * 1000,

            "batch_qps": (
                len(questions) / batch_seconds
            ),

            "mean_latency_ms": float(
                np.mean(single_times[method])
            ),

            "p50_latency_ms": float(
                np.percentile(single_times[method], 50)
            ),

            "p95_latency_ms": float(
                np.percentile(single_times[method], 95)
            ),

            "p99_latency_ms": float(
                np.percentile(single_times[method], 99)
            )
        }

        results.append(row)

        print("\n" + "=" * 70)
        print("RESULT:", method)
        print("=" * 70)

        # Do not print the full per-question results.

        printable = {
            k: v
            for k, v in row.items()
            if k not in [
                "retrieved_ids",
                "question_recall_scores",
                "question_precision_scores"
            ]
        }

        print(
            json.dumps(
                printable,
                indent=4,
                default=str
            )
        )

        with open(
            RESULT_DIR / f"{method}.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                row, f,
                indent=4,
                default=str
            )

    # ========================================================
    # 10. Compare retrieval overlap
    # ========================================================

    dense, bm25 = results

    overlaps = []

    for dense_ids, bm25_ids in zip(
        dense["retrieved_ids"],
        bm25["retrieved_ids"]
    ):

        overlaps.append(
            len(set(dense_ids) & set(bm25_ids))
            / TOP_K
        )

    dense_recall = np.asarray(
        dense["question_recall_scores"]
    )

    bm25_recall = np.asarray(
        bm25["question_recall_scores"]
    )

    comparison = {
        "top5_overlap": float(np.mean(overlaps)),

        "dense_better_questions": int(
            np.sum(dense_recall > bm25_recall + 1e-9)
        ),

        "bm25_better_questions": int(
            np.sum(bm25_recall > dense_recall + 1e-9)
        ),

        "equal_recall_questions": int(
            np.sum(
                np.abs(dense_recall - bm25_recall) <= 1e-9
            )
        )
    }

    print("\n" + "=" * 120)
    print("DENSE VS BM25")
    print("=" * 120)

    print(
        f"{'Method':<10}"
        f"{'Insert(s)':>12}"
        f"{'Build(s)':>10}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'IoU':>10}"
        f"{'Mean(ms)':>12}"
        f"{'P95(ms)':>12}"
        f"{'QPS':>12}"
    )

    for r in results:

        print(
            f"{r['method']:<10}"
            f"{r['insert_flush_seconds']:>12.3f}"
            f"{r['index_build_seconds']:>10.3f}"
            f"{r['recall']:>10.4f}"
            f"{r['precision']:>12.4f}"
            f"{r['iou']:>10.4f}"
            f"{r['mean_latency_ms']:>12.3f}"
            f"{r['p95_latency_ms']:>12.3f}"
            f"{r['batch_qps']:>12.1f}"
        )

    print("\nRETRIEVAL COMPLEMENTARITY")

    print(
        json.dumps(
            comparison,
            indent=4
        )
    )

    summary = {
        "results": results,
        "comparison": comparison,
        "batch_times_seconds": batch_times,
        "single_times_ms": single_times
    }

    with open(
        RESULT_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary, f,
            indent=4,
            default=str
        )

    print("\nResults saved:", RESULT_DIR)

finally:

    for name in collections.values():

        try:
            client.release_collection(name)
        except Exception:
            pass

    client.close()
