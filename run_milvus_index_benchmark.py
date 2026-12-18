
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from pymilvus import MilvusClient, DataType

from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count
from cached_embedding import CachedDashScopeEmbeddingFunction


URI = "http://127.0.0.1:19530"

DIM = 1024
TOP_K = 5
METRIC = "COSINE"
BATCH_REPEATS = 5

INDEX_CONFIGS = [
    {
        "name": "I01",
        "type": "FLAT",
        "build": {},
        "search_configs": [
            {}
        ]
    },

    {
        "name": "I02",
        "type": "IVF_FLAT",
        "build": {
            "nlist": 16
        },
        "search_configs": [
            {"nprobe": 1},
            {"nprobe": 4},
            {"nprobe": 16}
        ]
    },

    {
        "name": "I03",
        "type": "HNSW",
        "build": {
            "M": 16,
            "efConstruction": 100
        },
        "search_configs": [
            {"ef": 10},
            {"ef": 50},
            {"ef": 100}
        ]
    }
]


# ==========================================
# 1. Read embeddings directly from SQLite
# ==========================================

def read_cached_vectors(ef, texts):

    vectors = []

    for text in texts:

        row = ef.conn.execute(
            """
            SELECT vector FROM embeddings
            WHERE namespace = ? AND text = ?
            """,
            (ef.namespace, text)
        ).fetchone()

        if row is None:
            raise RuntimeError(
                "Embedding cache miss. "
                "No API request was made."
            )

        vector = np.frombuffer(
            row[0],
            dtype="<f4"
        )

        if len(vector) != DIM:
            raise ValueError(
                "Embedding dimension mismatch"
            )

        if not np.isfinite(vector).all():
            raise ValueError("Invalid embedding")

        if np.linalg.norm(vector) == 0:
            raise ValueError("Zero embedding")

        vectors.append(vector.tolist())

    return vectors


# ==========================================
# 2. Prepare fixed R03 data
# ==========================================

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

assert len(documents) == 1187
assert len(questions) == 472

ef = CachedDashScopeEmbeddingFunction()

try:

    chunk_vectors = read_cached_vectors(
        ef, documents
    )

    question_vectors = read_cached_vectors(
        ef, questions
    )

finally:
    ef.close()

print("Chunks:", len(documents))
print("Questions:", len(questions))
print("All embeddings loaded from SQLite.")
print("API requests: 0")

# Prepare identical entities for every index
entities = [
    {
        "id": i,
        "text": doc,
        "corpus_id": str(meta["corpus_id"]),
        "start_index": int(meta["start_index"]),
        "end_index": int(meta["end_index"]),
        "embedding": vector
    }

    for i, (doc, meta, vector) in enumerate(
        zip(
            documents,
            metadatas,
            chunk_vectors
        )
    )
]

omega_scores, _ = (
    evaluation._full_precision_score(metadatas)
)

omega_mean = float(np.mean(omega_scores))

# ==========================================
# 3. Define Milvus schema
# ==========================================

client = MilvusClient(uri=URI)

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
    dim=DIM
)


# ==========================================
# 4. Milvus search helper
# ==========================================

def search(collection_name, vectors, params):

    return client.search(
        collection_name=collection_name,
        data=vectors,
        anns_field="embedding",
        limit=TOP_K,
        search_params={
            "metric_type": METRIC,
            "params": params
        },
        output_fields=[
            "text",
            "corpus_id",
            "start_index",
            "end_index"
        ]
    )


# ==========================================
# 5. Run experiments
# ==========================================

run_id = uuid4().hex[:8]

output_dir = (
    Path("experiment_results/milvus_index")
    / run_id
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

summary = []
flat_ids = None

try:

    for config in INDEX_CONFIGS:

        name = config["name"]
        index_type = config["type"]

        collection_name = (
            f"ragbench_r03_{index_type.lower()}"
            f"_{run_id}"
        )

        print("\n" + "=" * 70)
        print("Index:", index_type)
        print("Collection:", collection_name)
        print("Build parameters:", config["build"])
        print("=" * 70, flush=True)

        # 5.1 Create collection without index
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            num_shards=1,
            consistency_level="Strong"
        )

        # 5.2 Insert and flush
        start = perf_counter()

        client.insert(
            collection_name=collection_name,
            data=entities
        )

        client.flush(
            collection_name=collection_name
        )

        insert_seconds = perf_counter() - start

        print(
            "Insert + flush seconds:",
            round(insert_seconds, 4)
        )

        # 5.3 Prepare index configuration
        index_params = (
            client.prepare_index_params()
        )

        index_params.add_index(
            field_name="embedding",
            index_name="embedding_index",
            index_type=index_type,
            metric_type=METRIC,
            params=config["build"]
        )

        # 5.4 Build index and wait for completion
        start = perf_counter()

        client.create_index(
            collection_name=collection_name,
            index_params=index_params,
            sync=True,
            timeout=180
        )

        index_seconds = perf_counter() - start

        # Inspect actual index information
        index_info = client.describe_index(
            collection_name=collection_name,
            index_name="embedding_index"
        )

        print(
            "Index build seconds:",
            round(index_seconds, 4)
        )

        print("Index information:", index_info)

        indexed_rows = index_info.get(
            "indexed_rows"
        )

        if index_type == "FLAT":
            full_index_coverage = None
        else:
            full_index_coverage = (
                indexed_rows is not None
                and int(indexed_rows) == len(entities)
            )

            if not full_index_coverage:
                print(
                    "WARNING: Full ANN index coverage "
                    "could not be verified.",
                    flush=True
                )

        # 5.5 Load collection
        start = perf_counter()

        client.load_collection(
            collection_name=collection_name,
            timeout=180
        )

        load_seconds = perf_counter() - start

        print(
            "Load seconds:",
            round(load_seconds, 4)
        )

        # Reuse the same index for different
        # search-time parameters
        for search_params in config["search_configs"]:

            print(
                "\nSearch parameters:",
                search_params,
                flush=True
            )

            # Warmup
            search(
                collection_name,
                question_vectors,
                search_params
            )

            # Batch latency
            batch_times = []

            for _ in range(BATCH_REPEATS):

                start = perf_counter()

                hits = search(
                    collection_name,
                    question_vectors,
                    search_params
                )

                batch_times.append(
                    perf_counter() - start
                )

            batch_median = float(
                np.median(batch_times)
            )

            assert len(hits) == len(questions)
            assert all(
                len(row) == TOP_K for row in hits
            )

            # Single-query latency
            single_times = []

            for vector in question_vectors:

                start = perf_counter()

                search(
                    collection_name,
                    [vector],
                    search_params
                )

                single_times.append(
                    (perf_counter() - start) * 1000
                )

            # IDs returned by Milvus
            hit_ids = [
                [int(hit["id"]) for hit in row]
                for row in hits
            ]

            # Ann recall against FLAT
            if index_type == "FLAT":

                flat_ids = hit_ids
                ann_recall = 1.0

            else:

                ann_recall = float(np.mean([
                    len(set(a) & set(b)) / TOP_K

                    for a, b in zip(
                        flat_ids,
                        hit_ids
                    )
                ]))

            # Convert Milvus IDs into the original
            # benchmark's metadata format
            retrieved_metas = [
                [
                    metadatas[chunk_id]
                    for chunk_id in row
                ]

                for row in hit_ids
            ]

            # Reuse the author's scoring method
            iou_scores, recall_scores, precision_scores = (
                evaluation._scores_from_dataset_and_retrievals(
                    retrieved_metas,
                    [TOP_K] * len(questions)
                )
            )

            record = {
                "experiment": name,
                "collection": collection_name,
                "index_type": index_type,
                "metric": METRIC,
                "top_k": TOP_K,
                "total_chunks": len(entities),

                "build_params": config["build"],
                "search_params": search_params,

                "indexed_rows": indexed_rows,
                "full_index_coverage": full_index_coverage,

                "insert_flush_seconds": insert_seconds,
                "index_build_seconds": index_seconds,
                "load_seconds": load_seconds,

                "recall_mean": float(
                    np.mean(recall_scores)
                ),
                "precision_mean": float(
                    np.mean(precision_scores)
                ),
                "iou_mean": float(
                    np.mean(iou_scores)
                ),
                "precision_omega_mean": omega_mean,
                "ann_recall": ann_recall,

                "batch_latency_ms": (
                    batch_median * 1000
                ),
                "batch_qps": (
                    len(questions) / batch_median
                ),
                "mean_latency_ms": float(
                    np.mean(single_times)
                ),
                "p50_latency_ms": float(
                    np.percentile(single_times, 50)
                ),
                "p95_latency_ms": float(
                    np.percentile(single_times, 95)
                )
            }

            summary.append(record)

            print("\nRESULT:")
            print(json.dumps(
                record,
                indent=4,
                default=str
            ))

            # Save progress after each configuration
            (output_dir / "summary.json").write_text(
                json.dumps(
                    summary,
                    indent=2,
                    default=str
                ),
                encoding="utf-8"
            )

        # Release memory but keep collection
        client.release_collection(
            collection_name=collection_name
        )

    # ==========================================
    # 6. Print final comparison
    # ==========================================

    print("\n" + "=" * 120)
    print("MILVUS INDEX COMPARISON")
    print("=" * 120)

    print(
        f"{'Index':<12}"
        f"{'Search params':<18}"
        f"{'Build(s)':>10}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'ANNRecall':>12}"
        f"{'Mean(ms)':>12}"
        f"{'P95(ms)':>12}"
        f"{'QPS':>10}"
    )

    for x in summary:

        print(
            f"{x['index_type']:<12}"
            f"{str(x['search_params']):<18}"
            f"{x['index_build_seconds']:>10.3f}"
            f"{x['recall_mean']:>10.4f}"
            f"{x['precision_mean']:>12.4f}"
            f"{x['ann_recall']:>12.4f}"
            f"{x['mean_latency_ms']:>12.3f}"
            f"{x['p95_latency_ms']:>12.3f}"
            f"{x['batch_qps']:>10.1f}"
        )

    print("\nResults saved:", output_dir)

finally:
    client.close()
