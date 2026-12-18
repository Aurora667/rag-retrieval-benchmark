
import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count
from cached_embedding import CachedDashScopeEmbeddingFunction


CONFIGS = {
    "R01": (800, 400),
    "R02": (400, 200),
    "R03": (400, 0),
    "R04": (200, 0)
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    choices=["all", *CONFIGS],
    default="all"
)

args = parser.parse_args()

output_dir = Path("experiment_results/recursive")
output_dir.mkdir(parents=True, exist_ok=True)

ef = CachedDashScopeEmbeddingFunction()

summary = []

try:

    for name, (size, overlap) in CONFIGS.items():

        if args.config != "all":
            if name != args.config:
                continue

        print("\n" + "=" * 60)
        print("Experiment:", name)
        print("Chunk size:", size)
        print("Chunk overlap:", overlap)
        print("Embedding model:", ef.model)
        print("Top-K: 5")
        print("=" * 60, flush=True)

        ef.reset_stats()

        # 1. Initialize the author's chunker
        chunker = RecursiveTokenChunker(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=openai_token_count
        )

        # 2. Initialize the author's benchmark
        evaluation = GeneralEvaluation()

        # Force it to use our embedding function
        evaluation.is_general = False

        start = perf_counter()

        # 3. Run the original evaluation method
        results = evaluation.run(
            chunker=chunker,
            embedding_function=ef,
            retrieve=5
        )

        elapsed = perf_counter() - start

        # 4. Inspect the chunk collection
        collection = (
            evaluation.chroma_client.get_collection(
                "auto_chunk",
                embedding_function=ef
            )
        )

        # 5. Collect metrics
        record = {
            "experiment": name,
            "chunker": "FixedTokenChunker",
            "chunk_size": size,
            "chunk_overlap": overlap,
            "embedding_model": ef.model,
            "dimension": ef.dimension,
            "chunker": "RecursiveTokenChunker",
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

        # 6. Save complete benchmark results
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

    # 7. Print comparison
    print("\n" + "=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    print(
        f"{'ID':<6}"
        f"{'Size':>6}"
        f"{'Overlap':>9}"
        f"{'Chunks':>9}"
        f"{'Recall':>11}"
        f"{'Precision':>11}"
        f"{'IoU':>11}"
        f"{'APIVecs':>9}"
    )

    for x in summary:

        print(
            f"{x['experiment']:<6}"
            f"{x['chunk_size']:>6}"
            f"{x['chunk_overlap']:>9}"
            f"{x['total_chunks']:>9}"
            f"{x['recall_mean']:>11.4f}"
            f"{x['precision_mean']:>11.4f}"
            f"{x['iou_mean']:>11.4f}"
            f"{x['api_vectors']:>9}"
        )

    print("\nTotal cached vectors:", ef.count())

finally:
    ef.close()
