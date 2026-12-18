
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chunking_evaluation.chunking import (
    FixedTokenChunker,
    RecursiveTokenChunker
)

from chunking_evaluation.utils import openai_token_count


CONFIGS = {
    "F01": ("fixed", 800, 400),
    "F02": ("fixed", 400, 200),
    "F03": ("fixed", 400, 0),
    "F04": ("fixed", 200, 0),

    "R01": ("recursive", 800, 400),
    "R02": ("recursive", 400, 200),
    "R03": ("recursive", 400, 0),
    "R04": ("recursive", 200, 0)
}

REPEATS = 5

folder = Path(
    "chunking_evaluation/evaluation_framework/"
    "general_evaluation_data/corpora"
)

# Load corpus before timing
corpora = {
    path.stem: path.read_text(encoding="utf-8")
    for path in sorted(folder.glob("*.md"))
}

total_source_tokens = sum(
    openai_token_count(text)
    for text in corpora.values()
)

print("Corpus count:", len(corpora))
print("Source tokens:", total_source_tokens)
print("Repeats:", REPEATS)

results = []

for name, (kind, size, overlap) in CONFIGS.items():

    print("\n" + "=" * 60)
    print("Experiment:", name)
    print("Chunk size:", size)
    print("Chunk overlap:", overlap)
    print("=" * 60, flush=True)

    # 1. Initialize chunker
    if kind == "fixed":

        chunker = FixedTokenChunker(
            encoding_name="cl100k_base",
            chunk_size=size,
            chunk_overlap=overlap
        )

    else:

        chunker = RecursiveTokenChunker(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=openai_token_count
        )

    # 2. Warmup
    for text in corpora.values():
        chunker.split_text(text)

    # 3. Measure pure chunking time
    times = []

    for i in range(REPEATS):

        all_chunks = []

        start = perf_counter()

        for text in corpora.values():

            all_chunks.extend(
                chunker.split_text(text)
            )

        elapsed = perf_counter() - start

        times.append(elapsed)

        print(
            f"Run {i + 1}: {elapsed:.6f} seconds",
            flush=True
        )

    # 4. Chunk length statistics
    # Not included in chunking time
    lengths = [
        openai_token_count(chunk)
        for chunk in all_chunks
    ]

    median_time = float(np.median(times))

    record = {
        "experiment": name,
        "chunker": kind,
        "chunk_size": size,
        "chunk_overlap": overlap,

        "total_chunks": len(all_chunks),

        "total_chunk_tokens": sum(lengths),

        "average_tokens": float(np.mean(lengths)),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "std_tokens": float(np.std(lengths)),

        "median_seconds": median_time,
        "mean_seconds": float(np.mean(times)),

        "tokens_per_second": (
            total_source_tokens / median_time
        ),

        "chunks_per_second": (
            len(all_chunks) / median_time
        ),

        "all_times_seconds": times
    }

    results.append(record)

    print(json.dumps(record, indent=4))

# 5. Final comparison
print("\n" + "=" * 105)
print("CHUNKING SPEED COMPARISON")
print("=" * 105)

print(
    f"{'ID':<6}"
    f"{'Size':>7}"
    f"{'Overlap':>9}"
    f"{'Chunks':>9}"
    f"{'AvgTokens':>12}"
    f"{'StdTokens':>12}"
    f"{'Time(s)':>12}"
    f"{'Tokens/s':>13}"
    f"{'Chunks/s':>13}"
)

for x in results:

    print(
        f"{x['experiment']:<6}"
        f"{x['chunk_size']:>7}"
        f"{x['chunk_overlap']:>9}"
        f"{x['total_chunks']:>9}"
        f"{x['average_tokens']:>12.2f}"
        f"{x['std_tokens']:>12.2f}"
        f"{x['median_seconds']:>12.6f}"
        f"{x['tokens_per_second']:>13.2f}"
        f"{x['chunks_per_second']:>13.2f}"
    )

# 6. Save results
output = Path(
    "experiment_results/split_speed/summary.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nResults saved:", output)
