import os
import json
import random
import uuid
from pathlib import Path
from collections import defaultdict
from time import perf_counter

import numpy as np

from pymilvus import MilvusClient
from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count

from cached_embedding import CachedDashScopeEmbeddingFunction


# ============================================================
# 1. Configuration
# ============================================================

URI = "http://127.0.0.1:19530"

BM25_RUN_ID = os.getenv(
    "BENCHMARK_BM25_RUN_ID",
    "891daea0"
)

DENSE_COLLECTION = f"ragbench_r03_dense_{BM25_RUN_ID}"
BM25_COLLECTION = f"ragbench_r03_bm25_{BM25_RUN_ID}"

DIMENSION = 1024
FINAL_TOP_K = 5
RRF_K = 60
HNSW_EF = 50

BATCH_REPEATS = 5

EXPERIMENTS = [
    {"id": "D01", "method": "DENSE", "depth": 5},
    {"id": "B01", "method": "BM25",  "depth": 5},
    {"id": "H01", "method": "RRF",   "depth": 5},
    {"id": "H02", "method": "RRF",   "depth": 10},
    {"id": "H03", "method": "RRF",   "depth": 20},
    {"id": "H04", "method": "RRF",   "depth": 50}
]

RUN_ID = uuid.uuid4().hex[:8]

RESULT_DIR = (
    Path("experiment_results")
    / "milvus_rrf"
    / RUN_ID
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

rng = random.Random(42)


# ============================================================
# 2. Prepare R03 metadata and questions
# ============================================================

print("Preparing R03 evaluation data...")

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
# 3. Load cached question vectors
# ============================================================

ef = CachedDashScopeEmbeddingFunction()

question_vectors = []

try:

    for question in questions:

        row = ef.conn.execute(
            """
            SELECT vector
            FROM embeddings
            WHERE namespace = ? AND text = ?
            """,
            (ef.namespace, question)
        ).fetchone()

        if row is None:
            raise RuntimeError(
                "Embedding cache miss: " + question[:100]
            )

        vector = np.frombuffer(
            row[0],
            dtype="<f4"
        )

        assert len(vector) == DIMENSION

        question_vectors.append(
            vector.tolist()
        )

finally:

    ef.close()

print("Cached question vectors:", len(question_vectors))
print("Embedding API requests: 0")


# ============================================================
# 4. Connect to existing collections
# ============================================================

client = MilvusClient(uri=URI)

for collection in [
    DENSE_COLLECTION,
    BM25_COLLECTION
]:

    if not client.has_collection(collection):
        raise RuntimeError(
            "Collection not found: " + collection
        )

    print("Loading:", collection)

    client.load_collection(collection)


# ============================================================
# 5. Dense retrieval
# ============================================================

def dense_search(query_indices, depth):

    data = [
        question_vectors[i]
        for i in query_indices
    ]

    return client.search(
        collection_name=DENSE_COLLECTION,
        anns_field="embedding",
        data=data,
        limit=depth,

        search_params={
            "metric_type": "COSINE",
            "params": {
                "ef": HNSW_EF
            }
        },

        output_fields=[
            "text",
            "corpus_id",
            "start_index",
            "end_index"
        ]
    )


# ============================================================
# 6. BM25 retrieval
# ============================================================

def bm25_search(query_indices, depth):

    data = [
        questions[i]
        for i in query_indices
    ]

    return client.search(
        collection_name=BM25_COLLECTION,
        anns_field="sparse",
        data=data,
        limit=depth,

        search_params={
            "metric_type": "BM25",
            "params": {}
        },

        output_fields=[
            "text",
            "corpus_id",
            "start_index",
            "end_index"
        ]
    )


# ============================================================
# 7. Manual RRF implementation
# ============================================================

def rrf_fusion(dense_ids, bm25_ids, k=60):

    scores = defaultdict(float)

    # Dense ranking contribution

    for rank, chunk_id in enumerate(
        dense_ids, start=1
    ):

        scores[chunk_id] += 1.0 / (k + rank)

    # BM25 ranking contribution

    for rank, chunk_id in enumerate(
        bm25_ids, start=1
    ):

        scores[chunk_id] += 1.0 / (k + rank)

    # Sort by descending RRF score.
    # Break exact score ties using chunk ID.

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )

    return ranked


# ============================================================
# 8. Unified retrieval pipeline
# ============================================================

def retrieve(config, query_indices):

    method = config["method"]
    depth = config["depth"]

    if method == "DENSE":

        hits = dense_search(
            query_indices, depth
        )

        ids = [
            [int(hit["id"]) for hit in row]
            for row in hits
        ]

        return {
            "ids": ids,
            "candidate_ids": ids,
            "fusion_seconds": 0.0
        }

    if method == "BM25":

        hits = bm25_search(
            query_indices, depth
        )

        ids = [
            [int(hit["id"]) for hit in row]
            for row in hits
        ]

        return {
            "ids": ids,
            "candidate_ids": ids,
            "fusion_seconds": 0.0
        }

    # Hybrid retrieval:
    # Both routes search independently.

    dense_hits = dense_search(
        query_indices, depth
    )

    bm25_hits = bm25_search(
        query_indices, depth
    )

    assert len(dense_hits) == len(query_indices)
    assert len(bm25_hits) == len(query_indices)

    start = perf_counter()

    final_ids = []
    candidate_ids = []

    for dense_row, bm25_row in zip(
        dense_hits, bm25_hits
    ):

        dense_ids = [
            int(hit["id"])
            for hit in dense_row
        ]

        bm25_ids = [
            int(hit["id"])
            for hit in bm25_row
        ]

        ranked = rrf_fusion(
            dense_ids,
            bm25_ids,
            k=RRF_K
        )

        all_ranked_ids = [
            chunk_id
            for chunk_id, score in ranked
        ]

        candidate_ids.append(all_ranked_ids)

        final_ids.append(
            all_ranked_ids[:FINAL_TOP_K]
        )

    fusion_seconds = perf_counter() - start

    return {
        "ids": final_ids,
        "candidate_ids": candidate_ids,
        "fusion_seconds": fusion_seconds
    }


# ============================================================
# 9. Benchmark scoring
# ============================================================

def evaluate_ids(ids):

    assert len(ids) == len(questions)

    retrieved_metas = [
        [metadatas[int(i)] for i in row]
        for row in ids
    ]

    valid_indices = [
        i for i, row in enumerate(retrieved_metas)
        if len(row) > 0
    ]

    full_df = evaluation.questions_df

    recall_scores = np.zeros(len(questions))
    precision_scores = np.zeros(len(questions))
    iou_scores = np.zeros(len(questions))

    if valid_indices:

        try:

            evaluation.questions_df = (
                full_df.iloc[valid_indices]
            )

            valid_metas = [
                retrieved_metas[i]
                for i in valid_indices
            ]

            iou, recall, precision = (
                evaluation._scores_from_dataset_and_retrievals(
                    valid_metas,

                    # Evaluate all supplied chunks.
                    [
                        len(row)
                        for row in valid_metas
                    ]
                )
            )

            recall_scores[valid_indices] = recall
            precision_scores[valid_indices] = precision
            iou_scores[valid_indices] = iou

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
            "recall": float(
                np.mean(recall_scores[mask])
            ),
            "precision": float(
                np.mean(precision_scores[mask])
            ),
            "iou": float(
                np.mean(iou_scores[mask])
            )
        }

    return {
        "recall": float(np.mean(recall_scores)),
        "precision": float(np.mean(precision_scores)),
        "iou": float(np.mean(iou_scores)),
        "per_corpus": per_corpus,
        "recall_scores": recall_scores.tolist(),
        "precision_scores": precision_scores.tolist()
    }


# ============================================================
# 10. Benchmark state
# ============================================================

batch_times = {
    c["id"]: []
    for c in EXPERIMENTS
}

single_times = {
    c["id"]: []
    for c in EXPERIMENTS
}

fusion_times = {
    c["id"]: []
    for c in EXPERIMENTS
}

retrievals = {}

all_indices = list(range(len(questions)))


try:

    # ========================================================
    # 11. Warmup all configurations
    # ========================================================

    print("\nWarming up...")

    for config in EXPERIMENTS:

        print(
            config["id"],
            config["method"],
            config["depth"]
        )

        retrieve(config, all_indices[:20])

    # ========================================================
    # 12. Batch search benchmark
    # ========================================================

    print("\nTesting batch search...")

    for repeat in range(BATCH_REPEATS):

        order = EXPERIMENTS.copy()
        rng.shuffle(order)

        print(
            "Round:", repeat + 1,
            [c["id"] for c in order]
        )

        for config in order:

            exp_id = config["id"]

            start = perf_counter()

            result = retrieve(
                config,
                all_indices
            )

            elapsed = perf_counter() - start

            batch_times[exp_id].append(
                elapsed
            )

            fusion_times[exp_id].append(
                result["fusion_seconds"]
            )

            retrievals[exp_id] = result

    # ========================================================
    # 13. Single-query latency benchmark
    # ========================================================

    print("\nTesting single-query latency...")

    for i in all_indices:

        order = EXPERIMENTS.copy()
        rng.shuffle(order)

        for config in order:

            start = perf_counter()

            retrieve(config, [i])

            elapsed = perf_counter() - start

            single_times[config["id"]].append(
                elapsed * 1000
            )

        if (i + 1) % 100 == 0:

            print(
                f"Completed {i + 1}/{len(questions)}"
            )

    # ========================================================
    # 14. Evaluate final Top-5 and candidate pool
    # ========================================================

    baseline_quality = evaluate_ids(
        retrievals["D01"]["ids"]
    )

    baseline_recall = np.asarray(
        baseline_quality["recall_scores"]
    )

    results = []

    for config in EXPERIMENTS:

        exp_id = config["id"]

        retrieval = retrievals[exp_id]

        final_ids = retrieval["ids"]

        candidates = retrieval["candidate_ids"]

        assert all(
            len(row) <= FINAL_TOP_K
            for row in final_ids
        )

        quality = evaluate_ids(final_ids)

        # Candidate pool recall before final Top-5 truncation

        candidate_quality = evaluate_ids(candidates)

        candidate_recall = (
            candidate_quality["recall"]
        )

        current_recall = np.asarray(
            quality["recall_scores"]
        )

        batch_seconds = float(
            np.median(batch_times[exp_id])
        )

        row = {
            "experiment": exp_id,
            "method": config["method"],
            "candidate_depth": config["depth"],
            "final_top_k": FINAL_TOP_K,
            "rrf_k": (
                RRF_K
                if config["method"] == "RRF"
                else None
            ),

            **quality,

            "candidate_pool_recall": candidate_recall,

            "mean_candidate_pool_size": float(
                np.mean([
                    len(row) for row in candidates
                ])
            ),

            "mean_returned_chunks": float(
                np.mean([
                    len(row) for row in final_ids
                ])
            ),

            "recall_loss_after_top5": (
                candidate_recall - quality["recall"]
            ),

            "better_than_dense_questions": int(
                np.sum(
                    current_recall > baseline_recall + 1e-9
                )
            ),

            "worse_than_dense_questions": int(
                np.sum(
                    current_recall < baseline_recall - 1e-9
                )
            ),

            "batch_latency_ms": batch_seconds * 1000,

            "batch_fusion_ms": float(
                np.median(fusion_times[exp_id]) * 1000
            ),

            "batch_qps": len(questions) / batch_seconds,

            "mean_latency_ms": float(
                np.mean(single_times[exp_id])
            ),

            "p50_latency_ms": float(
                np.percentile(single_times[exp_id], 50)
            ),

            "p95_latency_ms": float(
                np.percentile(single_times[exp_id], 95)
            ),

            "p99_latency_ms": float(
                np.percentile(single_times[exp_id], 99)
            ),

            "retrieved_ids": final_ids,
            "candidate_ids": candidates
        }

        results.append(row)

        printable = {
            k: v
            for k, v in row.items()
            if k not in [
                "retrieved_ids",
                "candidate_ids",
                "recall_scores",
                "precision_scores"
            ]
        }

        print("\n" + "=" * 70)
        print("RESULT:", exp_id)
        print("=" * 70)

        print(
            json.dumps(
                printable,
                indent=4,
                default=str
            )
        )

        with open(
            RESULT_DIR / f"{exp_id}.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                row, f,
                indent=4,
                default=str
            )

    # ========================================================
    # 15. Final comparison
    # ========================================================

    print("\n" + "=" * 130)
    print("RRF BENCHMARK COMPARISON")
    print("=" * 130)

    print(
        f"{'ID':<6}"
        f"{'Method':<8}"
        f"{'Depth':>7}"
        f"{'Pool':>9}"
        f"{'PoolRecall':>12}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'IoU':>10}"
        f"{'Mean(ms)':>12}"
        f"{'P95(ms)':>12}"
        f"{'QPS':>12}"
    )

    for r in results:

        print(
            f"{r['experiment']:<6}"
            f"{r['method']:<8}"
            f"{r['candidate_depth']:>7}"
            f"{r['mean_candidate_pool_size']:>9.2f}"
            f"{r['candidate_pool_recall']:>12.4f}"
            f"{r['recall']:>10.4f}"
            f"{r['precision']:>12.4f}"
            f"{r['iou']:>10.4f}"
            f"{r['mean_latency_ms']:>12.3f}"
            f"{r['p95_latency_ms']:>12.3f}"
            f"{r['batch_qps']:>12.1f}"
        )

    print("\nRRF FUSION COST")

    for r in results:

        print(
            r["experiment"],
            "Batch fusion ms:",
            round(r["batch_fusion_ms"], 4)
        )

    summary = {
        "run_id": RUN_ID,
        "dense_collection": DENSE_COLLECTION,
        "bm25_collection": BM25_COLLECTION,
        "rrf_k": RRF_K,
        "hnws_ef": HNSW_EF,
        "final_top_k": FINAL_TOP_K,
        "results": results,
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

    for collection in [
        DENSE_COLLECTION,
        BM25_COLLECTION
    ]:

        try:
            client.release_collection(collection)
        except Exception:
            pass

    client.close()
