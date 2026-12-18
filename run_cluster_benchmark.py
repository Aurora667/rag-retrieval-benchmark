
import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import ClusterSemanticChunker
from cached_embedding import CachedDashScopeEmbeddingFunction


CONFIGS = {
    "C01": (400, 50),
    "C02": (200, 50)
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    choices=["all", *CONFIGS],
    default="all"
)

args = parser.parse_args()

output_dir = Path("experiment_results/cluster")
output_dir.mkdir(parents=True, exist_ok=True)

ef = CachedDashScopeEmbeddingFunction()

summary = []

try:

    for name, (max_size, min_size) in CONFIGS.items():

        if args.config != "all":
            if name != args.config:
                continue

        print("\n" + "=" * 60)
        print("Experiment:", name)
        print("Max chunk size:", max_size)
        print("Initial chunk size:", min_size)
        print("Embedding model:", ef.model)
        print("Top-K: 5")
        print("=" * 60, flush=True)

        ef.reset_stats()

        # 1. Initialize semantic chunker
        chunker = ClusterSemanticChunker(
            embedding_function=ef,
            max_chunk_size=max_size,
            min_chunk_size=min_size
        )

        # 2. Initialize benchmark
        evaluation = GeneralEvaluation()
        evaluation.is_general = False

        start = perf_counter()

        print("Starting benchmark...", flush=True)

        # 3. Run original evaluation pipeline
        results = evaluation.run(
            chunker=chunker,
            embedding_function=ef,
            retrieve=5
        )

        elapsed = perf_counter() - start

        # 4. Get chunk collection
        collection = (
            evaluation.chroma_client.get_collection(
                "auto_chunk",
                embedding_function=ef
            )
        )

        # 5. Collect results
        record = {
            "experiment": name,
            "chunker": "ClusterSemanticChunker",
            "max_chunk_size": max_size,
            "min_chunk_size": min_size,
            "embedding_model": ef.model,
            "dimension": ef.dimension,
            "top_k": 5,

            "total_chunks": collection.count(),

            "recall_mean": float(
                results["recall_mean"]
            ),
            "precision_mean": float(
                results["precision_mean"]
            ),
            "iou_mean": float(
                results["iou_mean"]
            ),
            "precision_omega_mean": float(
                results["precision_omega_mean"]
            ),

            "cache_hits": ef.cache_hits,
            "api_vectors": ef.api_vectors,
            "elapsed_seconds": round(elapsed, 2)
        }

        summary.append(record)

        print("\nRESULT:")
        print(json.dumps(record, indent=4))

        # 6. Save benchmark results
        path = output_dir / f"{name}.json"

        path.write_text(
            json.dumps(
                {
                    "config": record,
                    "evaluation": results
                },
                indent=2,
                default=float
            ),
            encoding="utf-8"
        )

        # 7. Per-corpus scores
        print("\nPER-CORPUS RESULTS")

        for corpus, scores in (
            results["corpora_scores"].items()
        ):

            print(
                corpus,
                "Recall:",
                round(
                    float(np.mean(
                        scores["recall_scores"]
                    )), 6
                ),
                "Precision:",
                round(
                    float(np.mean(
                        scores["precision_scores"]
                    )), 6
                )
            )

    # 8. Final comparison
    print("\n" + "=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    print(
        f"{'ID':<6}"
        f"{'Max':>6}"
        f"{'Min':>6}"
        f"{'Chunks':>9}"
        f"{'Recall':>11}"
        f"{'Precision':>11}"
        f"{'IoU':>11}"
        f"{'APIVecs':>9}"
    )

    for x in summary:

        print(
            f"{x['experiment']:<6}"
            f"{x['max_chunk_size']:>6}"
            f"{x['min_chunk_size']:>6}"
            f"{x['total_chunks']:>9}"
            f"{x['recall_mean']:>11.4f}"
            f"{x['precision_mean']:>11.4f}"
            f"{x['iou_mean']:>11.4f}"
            f"{x['api_vectors']:>9}"
        )

    print("\nTotal cached vectors:", ef.count())

finally:
    ef.close()
