
import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from chunking_evaluation import GeneralEvaluation

from chunking_evaluation.chunking import (
    FixedTokenChunker,
    RecursiveTokenChunker,
    ClusterSemanticChunker
)

from chunking_evaluation.utils import openai_token_count
from cached_embedding import CachedDashScopeEmbeddingFunction


CONFIGS = {
    "F01": ("fixed", 800, 400),
    "F02": ("fixed", 400, 200),
    "F03": ("fixed", 400, 0),
    "F04": ("fixed", 200, 0),

    "R01": ("recursive", 800, 400),
    "R02": ("recursive", 400, 200),
    "R03": ("recursive", 400, 0),
    "R04": ("recursive", 200, 0),

    "C01": ("cluster", 400, 50)
}

TOP_K = 5
BATCH_REPEATS = 5
SINGLE_REPEATS = 3


# Prevent accidental new API requests
class CacheOnlyEmbeddingFunction(
    CachedDashScopeEmbeddingFunction
):

    def __call__(self, input):

        texts = list(input)

        for text in dict.fromkeys(texts):

            row = self.conn.execute(
                """
                SELECT 1 FROM embeddings
                WHERE namespace = ? AND text = ?
                """,
                (self.namespace, text)
            ).fetchone()

            if row is None:
                raise RuntimeError(
                    "Embedding cache miss. "
                    "Stopped without calling API."
                )

        return super().__call__(texts)


def create_chunker(kind, size, extra, ef):

    if kind == "fixed":

        return FixedTokenChunker(
            encoding_name="cl100k_base",
            chunk_size=size,
            chunk_overlap=extra
        )

    if kind == "recursive":

        return RecursiveTokenChunker(
            chunk_size=size,
            chunk_overlap=extra,
            length_function=openai_token_count
        )

    if kind == "cluster":

        return ClusterSemanticChunker(
            embedding_function=ef,
            max_chunk_size=size,
            min_chunk_size=extra
        )

    raise ValueError(kind)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    choices=["all", *CONFIGS],
    default="all"
)

args = parser.parse_args()

output_dir = Path("experiment_results/speed")
output_dir.mkdir(parents=True, exist_ok=True)

ef = CacheOnlyEmbeddingFunction()

summary = []

try:

    evaluation = GeneralEvaluation()
    evaluation.is_general = False

    # 1. Load question embeddings from cache
    questions = (
        evaluation.questions_df
        .sort_index()["question"]
        .tolist()
    )

    question_vectors = ef(questions)

    print("Questions:", len(questions))
    print("Embedding dimension:", len(question_vectors[0]))

    for name, (kind, size, extra) in CONFIGS.items():

        if args.config != "all":
            if name != args.config:
                continue

        print("\n" + "=" * 60)
        print("Experiment:", name)
        print("=" * 60, flush=True)

        ef.reset_stats()

        # 2. Prepare chunk collection and index
        # Do not count this as retrieval time
        build_start = perf_counter()

        chunker = create_chunker(
            kind, size, extra, ef
        )

        collection = evaluation._chunker_to_collection(
            chunker,
            ef
        )

        build_seconds = perf_counter() - build_start

        total_chunks = collection.count()

        print("Chunks:", total_chunks)
        print("Build seconds:", round(build_seconds, 3))
        print("New API vectors:", ef.api_vectors)

        # 3. Warm up the index
        collection.query(
            query_embeddings=question_vectors,
            n_results=TOP_K
        )

        print("Warmup complete", flush=True)

        # 4. Batch retrieval benchmark
        batch_times = []

        for _ in range(BATCH_REPEATS):

            start = perf_counter()

            result = collection.query(
                query_embeddings=question_vectors,
                n_results=TOP_K
            )

            batch_times.append(
                perf_counter() - start
            )

        batch_median = float(
            np.median(batch_times)
        )

        # 5. Single-query latency benchmark
        single_times = []

        for _ in range(SINGLE_REPEATS):

            for vector in question_vectors:

                start = perf_counter()

                result = collection.query(
                    query_embeddings=[vector],
                    n_results=TOP_K
                )

                single_times.append(
                    (perf_counter() - start) * 1000
                )

        # 6. Collect speed metrics
        record = {
            "experiment": name,
            "chunker": kind,
            "total_chunks": total_chunks,
            "top_k": TOP_K,
            "questions": len(questions),

            "build_seconds": build_seconds,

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
            ),

            "p99_latency_ms": float(
                np.percentile(single_times, 99)
            ),

            "sequential_qps": (
                1000 / float(np.mean(single_times))
            ),

            "single_query_samples": len(single_times),

            "api_vectors": ef.api_vectors
        }

        summary.append(record)

        print(json.dumps(record, indent=4))

        # 7. Save results
        path = output_dir / f"{name}.json"

        path.write_text(
            json.dumps(
                {
                    "metrics": record,
                    "batch_times_seconds": batch_times,
                    "single_times_ms": single_times
                },
                indent=2
            ),
            encoding="utf-8"
        )

    print("\n" + "=" * 100)
    print("SPEED COMPARISON")
    print("=" * 100)

    print(
        f"{'ID':<6}"
        f"{'Chunks':>8}"
        f"{'Batch ms':>12}"
        f"{'Mean ms':>12}"
        f"{'P50 ms':>12}"
        f"{'P95 ms':>12}"
        f"{'P99 ms':>12}"
        f"{'QPS':>12}"
    )

    for x in summary:

        print(
            f"{x['experiment']:<6}"
            f"{x['total_chunks']:>8}"
            f"{x['batch_latency_ms']:>12.2f}"
            f"{x['mean_latency_ms']:>12.3f}"
            f"{x['p50_latency_ms']:>12.3f}"
            f"{x['p95_latency_ms']:>12.3f}"
            f"{x['p99_latency_ms']:>12.3f}"
            f"{x['batch_qps']:>12.2f}"
        )

finally:
    ef.close()
