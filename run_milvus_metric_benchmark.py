import json
import random
import uuid
from pathlib import Path
from time import perf_counter

import numpy as np

from pymilvus import MilvusClient, DataType
from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count
from cached_embedding import CachedDashScopeEmbeddingFunction


# ============================================================
# 1. Experiment configuration
# ============================================================

URI = "http://127.0.0.1:19530"
DIMENSION = 1024
TOP_K = 5

INDEX_TYPE = "HNSW"
BUILD_PARAMS = {
    "M": 16,
    "efConstruction": 100
}

SEARCH_PARAMS = {
    "ef": 50
}

METRICS = ["COSINE", "IP", "L2"]
BATCH_REPEATS = 5

RUN_ID = uuid.uuid4().hex[:8]

RESULT_DIR = (
    Path("experiment_results")
    / "milvus_metric"
    / RUN_ID
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load existing embeddings from SQLite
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
        ).copy()

        if len(vector) != DIMENSION:
            raise RuntimeError("Invalid embedding dimension")

        vectors.append(vector)

    return np.asarray(vectors, dtype=np.float32)


# ============================================================
# 3. Prepare R03 chunks and benchmark questions
# ============================================================

print("Preparing R03 data...", flush=True)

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

assert len(documents) == 1187
assert len(questions) == 472

print("Chunks:", len(documents))
print("Questions:", len(questions))
print("Embedding model:", model_name)
print("Embedding API requests: 0")


# ============================================================
# 4. Inspect vector norms
# ============================================================

def norm_statistics(vectors):

    norms = np.linalg.norm(
        vectors.astype(np.float64),
        axis=1
    )

    return {
        "min": float(np.min(norms)),
        "max": float(np.max(norms)),
        "mean": float(np.mean(norms)),
        "std": float(np.std(norms)),
        "max_deviation_from_1": float(
            np.max(np.abs(norms - 1))
        ),
        "near_unit_count": int(
            np.sum(np.abs(norms - 1) < 1e-5)
        ),
        "total": len(norms)
    }


norm_results = {
    "chunks": norm_statistics(chunk_vectors),
    "questions": norm_statistics(question_vectors)
}

print("\n" + "=" * 70)
print("VECTOR NORM STATISTICS")
print("=" * 70)

print(json.dumps(norm_results, indent=4))


# ============================================================
# 5. Compute exact Top-K for each metric
# ============================================================

print("\nComputing exact nearest neighbors...")

X = chunk_vectors.astype(np.float64)
Q = question_vectors.astype(np.float64)

x_norm = np.linalg.norm(X, axis=1)
q_norm = np.linalg.norm(Q, axis=1)

if np.any(x_norm == 0) or np.any(q_norm == 0):
    raise RuntimeError("Zero-norm embedding detected")

# Shape: (472, 1187)

ip_scores = Q @ X.T

cosine_scores = ip_scores / (
    q_norm[:, None] * x_norm[None, :]
)

l2_scores = np.maximum(
    q_norm[:, None] ** 2
    + x_norm[None, :] ** 2
    - 2 * ip_scores,
    0
)

exact_ids = {
    "COSINE": np.argsort(
        -cosine_scores, axis=1, kind="stable"
    )[:, :TOP_K],

    "IP": np.argsort(
        -ip_scores, axis=1, kind="stable"
    )[:, :TOP_K],

    "L2": np.argsort(
        l2_scores, axis=1, kind="stable"
    )[:, :TOP_K]
}


def topk_overlap(actual_ids, reference_ids):

    scores = []

    for actual, reference in zip(
        actual_ids, reference_ids
    ):
        intersection = (
            set(actual) & set(reference)
        )

        scores.append(
            len(intersection) / TOP_K
        )

    return float(np.mean(scores))


def evaluate_ids(ids):

    retrieved_metadatas = [
        [metadatas[int(i)] for i in row]
        for row in ids
    ]

    iou, recall, precision = (
        evaluation._scores_from_dataset_and_retrievals(
            retrieved_metadatas,
            [TOP_K] * len(questions)
        )
    )

    return {
        "recall": float(np.mean(recall)),
        "precision": float(np.mean(precision)),
        "iou": float(np.mean(iou))
    }


exact_results = {}

print("\n" + "=" * 70)
print("EXACT METRIC COMPARISON")
print("=" * 70)

for metric in METRICS:

    exact_results[metric] = {
        **evaluate_ids(exact_ids[metric]),

        "topk_overlap_with_cosine": topk_overlap(
            exact_ids[metric],
            exact_ids["COSINE"]
        )
    }

    print(
        metric,
        json.dumps(exact_results[metric])
    )


# ============================================================
# 6. Prepare Milvus entities
# ============================================================

client = MilvusClient(uri=URI)

entities = []

for i, (document, metadata) in enumerate(
    zip(documents, metadatas)
):
    entities.append({
        "id": i,
        "text": document,
        "corpus_id": str(metadata["corpus_id"]),
        "start_index": int(metadata["start_index"]),
        "end_index": int(metadata["end_index"]),
        "embedding": chunk_vectors[i].tolist()
    })

query_data = question_vectors.tolist()

collections = {}
build_results = {}
batch_times = {
    metric: [] for metric in METRICS
}
single_times = {
    metric: [] for metric in METRICS
}
search_results = {}

rng = random.Random(42)


def search(metric, data):

    return client.search(
        collection_name=collections[metric],
        data=data,
        anns_field="embedding",

        search_params={
            "metric_type": metric,
            "params": SEARCH_PARAMS
        },

        limit=TOP_K,

        output_fields=[
            "text",
            "corpus_id",
            "start_index",
            "end_index"
        ]
    )


try:

    # ========================================================
    # 7. Build three HNSW indexes
    # ========================================================

    for metric in METRICS:

        name = (
            f"ragbench_r03_metric_"
            f"{metric.lower()}_{RUN_ID}"
        )

        print("\n" + "=" * 70)
        print("Metric:", metric)
        print("Collection:", name)
        print("Index:", INDEX_TYPE)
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

        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=DIMENSION
        )

        client.create_collection(
            collection_name=name,
            schema=schema,
            num_shards=1,
            consistency_level="Strong"
        )

        collections[metric] = name

        # Insert and flush

        start = perf_counter()

        client.insert(
            collection_name=name,
            data=entities
        )

        client.flush(collection_name=name)

        insert_seconds = perf_counter() - start

        # Build HNSW

        index_params = (
            client.prepare_index_params()
        )

        index_params.add_index(
            field_name="embedding",
            index_name="embedding_index",
            index_type=INDEX_TYPE,
            metric_type=metric,
            params=BUILD_PARAMS
        )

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

        print("Index info:", index_info)

        # Load index

        start = perf_counter()

        client.load_collection(
            collection_name=name
        )

        load_seconds = perf_counter() - start

        build_results[metric] = {
            "collection": name,
            "insert_flush_seconds": insert_seconds,
            "build_seconds": build_seconds,
            "load_seconds": load_seconds,
            "index_info": index_info
        }

        print("Insert + flush:", insert_seconds)
        print("Build:", build_seconds)
        print("Load:", load_seconds)

    # ========================================================
    # 8. Warmup
    # ========================================================

    print("\nWarming up all indexes...")

    for metric in METRICS:

        search(metric, query_data)

    # ========================================================
    # 9. Randomized batch latency benchmark
    # ========================================================

    print("\nTesting batch search speed...")

    for repeat in range(BATCH_REPEATS):

        order = METRICS.copy()
        rng.shuffle(order)

        print(
            "Batch round",
            repeat + 1,
            "Order:",
            order
        )

        for metric in order:

            start = perf_counter()

            result = search(metric, query_data)

            elapsed = perf_counter() - start

            batch_times[metric].append(elapsed)

            search_results[metric] = [
                [int(hit["id"]) for hit in hits]
                for hits in result
            ]

    # ========================================================
    # 10. Randomized single-query latency benchmark
    # ========================================================

    print("\nTesting single-query latency...")

    for i, vector in enumerate(query_data):

        order = METRICS.copy()
        rng.shuffle(order)

        for metric in order:

            start = perf_counter()

            search(metric, [vector])

            elapsed = perf_counter() - start

            single_times[metric].append(
                elapsed * 1000
            )

        if (i + 1) % 100 == 0:
            print(
                f"Completed {i + 1}/{len(query_data)}"
            )

    # ========================================================
    # 11. Evaluate retrieval quality
    # ========================================================

    results = []

    for metric in METRICS:

        ids = search_results[metric]

        assert len(ids) == len(questions)
        assert all(len(row) == TOP_K for row in ids)

        quality = evaluate_ids(ids)

        batch_seconds = float(
            np.median(batch_times[metric])
        )

        row = {
            "metric": metric,
            "index_type": INDEX_TYPE,
            "embedding_model": model_name,
            "dimension": DIMENSION,
            "total_chunks": len(documents),
            "questions": len(questions),
            "top_k": TOP_K,
            "build_params": BUILD_PARAMS,
            "search_params": SEARCH_PARAMS,

            **build_results[metric],
            **quality,

            "exact_recall": exact_results[metric]["recall"],
            "exact_precision": exact_results[metric]["precision"],

            "ann_recall": topk_overlap(
                ids,
                exact_ids[metric]
            ),

            "overlap_with_hnsw_cosine": topk_overlap(
                ids,
                search_results["COSINE"]
            ),

            "batch_latency_ms": batch_seconds * 1000,

            "batch_qps": len(questions) / batch_seconds,

            "mean_latency_ms": float(
                np.mean(single_times[metric])
            ),

            "p50_latency_ms": float(
                np.percentile(single_times[metric], 50)
            ),

            "p95_latency_ms": float(
                np.percentile(single_times[metric], 95)
            ),

            "p99_latency_ms": float(
                np.percentile(single_times[metric], 99)
            )
        }

        results.append(row)

        print("\n" + "=" * 70)
        print("RESULT:", metric)
        print("=" * 70)

        print(json.dumps(row, indent=4, default=str))

        with open(
            RESULT_DIR / f"{metric}.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                row, f,
                indent=4,
                default=str
            )

    # ========================================================
    # 12. Final comparison
    # ========================================================

    print("\n" + "=" * 120)
    print("MILVUS METRIC COMPARISON")
    print("=" * 120)

    print(
        f"{'Metric':<10}"
        f"{'Build(s)':>10}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'IoU':>10}"
        f"{'ANNRecall':>12}"
        f"{'Mean(ms)':>12}"
        f"{'P95(ms)':>12}"
        f"{'QPS':>12}"
    )

    for r in results:

        print(
            f"{r['metric']:<10}"
            f"{r['build_seconds']:>10.3f}"
            f"{r['recall']:>10.4f}"
            f"{r['precision']:>12.4f}"
            f"{r['iou']:>10.4f}"
            f"{r['ann_recall']:>12.4f}"
            f"{r['mean_latency_ms']:>12.3f}"
            f"{r['p95_latency_ms']:>12.3f}"
            f"{r['batch_qps']:>12.1f}"
        )

    summary = {
        "run_id": RUN_ID,
        "vector_norms": norm_results,
        "exact_results": exact_results,
        "milvus_results": results,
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
