import os
import json
import math
import hashlib
import sqlite3
import argparse

from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from dotenv import load_dotenv

from chunking_evaluation import GeneralEvaluation
from chunking_evaluation.chunking import RecursiveTokenChunker
from chunking_evaluation.utils import openai_token_count


# ============================================================
# 1. Configuration
# ============================================================

load_dotenv(Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("DASHSCOPE_API_KEY")

RERANK_URL = os.getenv("DASHSCOPE_RERANK_URL")

RERANK_MODEL = os.getenv(
    "DASHSCOPE_RERANK_MODEL",
    "qwen3.7-text-rerank"
)

RERANK_INSTRUCT = (
    "Given a technical question, retrieve "
    "relevant passages that directly answer "
    "the question."
)

TOP_N = 5

RRF_RUN_ID = os.getenv(
    "BENCHMARK_RRF_RUN_ID",
    "65b370e0"
)

SOURCE_FILE = (
    Path("experiment_results/milvus_rrf")
    / RRF_RUN_ID
    / "H01.json"
)

RESULT_DIR = Path("experiment_results/rerank/H01-R")

if RRF_RUN_ID != "65b370e0":
    RESULT_DIR = RESULT_DIR / RRF_RUN_ID

CACHE_FILE = Path(
    "experiment_cache/rerank.sqlite3"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CACHE_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

args = parser.parse_args()

if args.limit is not None and args.limit <= 0:
    parser.error("--limit must be positive")

if not API_KEY:
    raise RuntimeError(
        "Missing DASHSCOPE_API_KEY"
    )

if not RERANK_URL:
    raise RuntimeError(
        "Missing DASHSCOPE_RERANK_URL"
    )


# ============================================================
# 2. Load previous H01 retrieval results
# ============================================================

with open(
    SOURCE_FILE,
    "r",
    encoding="utf-8"
) as f:

    previous = json.load(f)

candidate_ids = previous["candidate_ids"]
baseline_ids = previous["retrieved_ids"]

assert len(candidate_ids) == 472
assert len(baseline_ids) == 472

for candidates, baseline in zip(
    candidate_ids, baseline_ids
):
    assert candidates[:TOP_N] == baseline

    assert len(candidates) >= TOP_N

    assert len(candidates) == len(set(candidates))

print("Experiment: H01-R")
print("Rerank model:", RERANK_MODEL)
print("Previous result:", SOURCE_FILE)


# ============================================================
# 3. Prepare R03 documents and benchmark
# ============================================================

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


if args.limit is None:

    question_count = len(questions)

else:

    question_count = min(
        args.limit,
        len(questions)
    )

print("Total chunks:", len(documents))
print("Questions to evaluate:", question_count)

print(
    "Candidate pairs:",
    sum(
        len(row)
        for row in candidate_ids[:question_count]
    )
)

print("Embedding API requests: 0")
print("Milvus search requests: 0")


# ============================================================
# 4. Benchmark scoring
# ============================================================

def evaluate_ids(ids):

    metadata_rows = [
        [metadatas[int(i)] for i in row]
        for row in ids
    ]

    full_df = evaluation.questions_df

    try:

        evaluation.questions_df = (
            full_df.iloc[:len(ids)]
        )

        iou, recall, precision = (
            evaluation._scores_from_dataset_and_retrievals(
                metadata_rows,
                [
                    len(row)
                    for row in metadata_rows
                ]
            )
        )

        recall = np.asarray(recall)
        precision = np.asarray(precision)
        iou = np.asarray(iou)

        per_corpus = {}

        for corpus in evaluation.questions_df[
            "corpus_id"
        ].unique():

            mask = (
                evaluation.questions_df[
                    "corpus_id"
                ].to_numpy() == corpus
            )

            per_corpus[str(corpus)] = {
                "questions": int(np.sum(mask)),
                "recall": float(np.mean(recall[mask])),
                "precision": float(np.mean(precision[mask])),
                "iou": float(np.mean(iou[mask]))
            }

        return {
            "recall": float(np.mean(recall)),
            "precision": float(np.mean(precision)),
            "iou": float(np.mean(iou)),
            "recall_scores": recall.tolist(),
            "precision_scores": precision.tolist(),
            "per_corpus": per_corpus
        }

    finally:

        evaluation.questions_df = full_df


# Verify the original H01 result before spending money.

full_baseline = evaluate_ids(baseline_ids)

assert np.isclose(
    full_baseline["recall"],
    previous["recall"]
)

assert np.isclose(
    full_baseline["precision"],
    previous["precision"]
)

assert np.isclose(
    full_baseline["iou"],
    previous["iou"]
)

print("\nH01 baseline verified.")

baseline = evaluate_ids(
    baseline_ids[:question_count]
)

pool = evaluate_ids(
    candidate_ids[:question_count]
)

print("Baseline recall:", baseline["recall"])
print("Candidate pool recall:", pool["recall"])


# ============================================================
# 5. Persistent rerank cache
# ============================================================

conn = sqlite3.connect(CACHE_FILE)

conn.execute(
    """
    CREATE TABLE IF NOT EXISTS rerank_cache (
        cache_key TEXT PRIMARY KEY,
        response TEXT NOT NULL,
        latency_ms REAL NOT NULL
    )
    """
)

conn.commit()

cache_hits = 0
api_requests = 0
api_candidate_pairs = 0

original_api_times = []
fresh_api_times = []


def make_cache_key(payload):

    signature = json.dumps(
        {
            "url": RERANK_URL,
            "payload": payload
        },
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        signature.encode("utf-8")
    ).hexdigest()


# ============================================================
# 6. Qwen Rerank HTTP client
# ============================================================

client = httpx.Client(
    timeout=60.0,
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
)


def validate_results(items, candidate_count):

    if not isinstance(items, list):
        raise RuntimeError(
            "Invalid rerank response"
        )

    if len(items) != TOP_N:
        raise RuntimeError(
            "Unexpected rerank result count"
        )

    seen = set()
    validated = []

    for item in items:

        index = item["index"]
        score = float(
            item["relevance_score"]
        )

        if (
            type(index) is not int
            or not 0 <= index < candidate_count
        ):
            raise RuntimeError(
                f"Invalid rerank index: {index}"
            )

        if index in seen:
            raise RuntimeError(
                f"Duplicate rerank index: {index}"
            )

        if (
            not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            raise RuntimeError(
                "Invalid rerank score"
            )

        seen.add(index)

        validated.append({
            "index": index,
            "relevance_score": score
        })

    return sorted(
        validated,
        key=lambda item: (
            -item["relevance_score"],
            item["index"]
        )
    )


# ============================================================
# 7. Rerank a single question
# ============================================================

def rerank(question, candidates):

    global cache_hits
    global api_requests
    global api_candidate_pairs

    # Use original chunk text, not embedding vectors.

    texts = [
        documents[int(i)]
        for i in candidates
    ]

    payload = {
        "model": RERANK_MODEL,

        "input": {
            "query": question,
            "documents": texts
        },

        "parameters": {
            "top_n": TOP_N,
            "return_documents": False,
            "instruct": RERANK_INSTRUCT
        }
    }

    cache_key = make_cache_key(payload)

    # Check cache first

    row = conn.execute(
        """
        SELECT response, latency_ms
        FROM rerank_cache
        WHERE cache_key = ?
        """,
        (cache_key,)
    ).fetchone()

    if row is not None:

        cache_hits += 1

        ranked = validate_results(
            json.loads(row[0]),
            len(candidates)
        )

        original_api_times.append(
            float(row[1])
        )

    else:

        # Call Rerank API

        start = perf_counter()

        response = client.post(
            RERANK_URL,
            json=payload
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        api_requests += 1

        api_candidate_pairs += len(candidates)

        response.raise_for_status()

        data = response.json()

        if data.get("code"):

            raise RuntimeError(
                f"Rerank API error: "
                f"{data.get('code')} - "
                f"{data.get('message')}"
            )

        ranked = validate_results(
            data.get("output", {}).get("results"),
            len(candidates)
        )

        # Save immediately after each successful request.

        conn.execute(
            """
            INSERT OR REPLACE INTO rerank_cache
            (cache_key, response, latency_ms)
            VALUES (?, ?, ?)
            """,
            (
                cache_key,
                json.dumps(ranked),
                elapsed_ms
            )
        )

        conn.commit()

        original_api_times.append(elapsed_ms)
        fresh_api_times.append(elapsed_ms)

    # The API returns positions within its input list.
    # Convert those positions back to original chunk IDs.

    final_results = []

    for item in ranked:

        chunk_id = int(
            candidates[item["index"]]
        )

        final_results.append({
            "chunk_id": chunk_id,
            "rerank_score": item["relevance_score"]
        })

    return final_results


# ============================================================
# 8. Run rerank benchmark
# ============================================================

reranked_ids = []
reranked_details = []

start_time = perf_counter()

try:

    print("\nStarting rerank benchmark...")

    for i in range(question_count):

        result = rerank(
            questions[i],
            candidate_ids[i]
        )

        ids = [
            item["chunk_id"]
            for item in result
        ]

        reranked_ids.append(ids)
        reranked_details.append(result)

        if i == 0:

            print("\nFIRST QUESTION EXAMPLE")
            print("Question:", questions[i])
            print("Candidate IDs:", candidate_ids[i])
            print("RRF Top-5:", baseline_ids[i])
            print("Rerank Top-5:", ids)
            print("Rerank scores:", result)

        if (
            (i + 1) % 10 == 0
            or i + 1 == question_count
        ):

            elapsed = (
                perf_counter() - start_time
            )

            print(
                f"Progress: {i + 1}/{question_count} | "
                f"API calls: {api_requests} | "
                f"Cache hits: {cache_hits} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    rerank_wall_seconds = (
        perf_counter() - start_time
    )

finally:

    client.close()
    conn.close()


# ============================================================
# 9. Evaluate reranked results
# ============================================================

quality = evaluate_ids(reranked_ids)

baseline_recall = np.asarray(
    baseline["recall_scores"]
)

reranked_recall = np.asarray(
    quality["recall_scores"]
)

delta = (
    reranked_recall - baseline_recall
)

overlaps = []

for before, after in zip(
    baseline_ids[:question_count],
    reranked_ids
):

    overlap = (
        len(set(before) & set(after))
        / TOP_N
    )

    overlaps.append(overlap)


def latency_statistics(values):

    if not values:

        return None

    return {
        "samples": len(values),
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(
            np.percentile(values, 50)
        ),
        "p95_ms": float(
            np.percentile(values, 95)
        ),
        "p99_ms": float(
            np.percentile(values, 99)
        )
    }


summary = {
    "experiment": "H01-R",
    "rerank_model": RERANK_MODEL,
    "rerank_instruct": RERANK_INSTRUCT,
    "questions": question_count,
    "top_n": TOP_N,

    "mean_candidate_pool_size": float(
        np.mean([
            len(row)
            for row in candidate_ids[:question_count]
        ])
    ),

    "candidate_pool_recall": pool["recall"],

    "baseline": baseline,
    "reranked": quality,

    "recall_improvement": (
        quality["recall"] - baseline["recall"]
    ),

    "precision_improvement": (
        quality["precision"] - baseline["precision"]
    ),

    "iou_improvement": (
        quality["iou"] - baseline["iou"]
    ),

    "recall_loss_after_rerank": (
        pool["recall"] - quality["recall"]
    ),

    "better_questions": int(
        np.sum(delta > 1e-9)
    ),

    "worse_questions": int(
        np.sum(delta < -1e-9)
    ),

    "equal_questions": int(
        np.sum(np.abs(delta) <= 1e-9)
    ),

    "top5_overlap_with_rrf": float(
        np.mean(overlaps)
    ),

    "api_requests": api_requests,
    "api_candidate_pairs": api_candidate_pairs,
    "cache_hits": cache_hits,

    "rerank_wall_seconds": rerank_wall_seconds,

    "original_api_latency": latency_statistics(
        original_api_times
    ),

    "fresh_api_latency": latency_statistics(
        fresh_api_times
    ),

    "reranked_ids": reranked_ids,
    "reranked_details": reranked_details
}


# ============================================================
# 10. Final comparison
# ============================================================

print("\n" + "=" * 90)
print("H01 RRF VS H01-R RERANK")
print("=" * 90)

print(
    f"{'Metric':<25}"
    f"{'H01':>15}"
    f"{'H01-R':>15}"
    f"{'Delta(pp)':>15}"
)

for key in ["recall", "precision", "iou"]:

    old = baseline[key] * 100
    new = quality[key] * 100

    print(
        f"{key:<25}"
        f"{old:>14.4f}%"
        f"{new:>14.4f}%"
        f"{new-old:>+15.4f}"
    )

print(
    "\nCandidate pool recall:",
    pool["recall"]
)

print(
    "Better questions:",
    summary["better_questions"]
)

print(
    "Worse questions:",
    summary["worse_questions"]
)

print(
    "Equal questions:",
    summary["equal_questions"]
)

print(
    "Top-5 overlap:",
    summary["top5_overlap_with_rrf"]
)

print("\nPER-CORPUS COMPARISON")

print(
    f"{'Corpus':<25}"
    f"{'H01 Recall':>15}"
    f"{'Rerank Recall':>15}"
    f"{'Delta(pp)':>15}"
)

for corpus, scores in quality["per_corpus"].items():

    old = (
        baseline["per_corpus"][corpus]["recall"]
        * 100
    )

    new = scores["recall"] * 100

    print(
        f"{corpus:<25}"
        f"{old:>14.4f}%"
        f"{new:>14.4f}%"
        f"{new-old:>+15.4f}"
    )

print("\nRERANK API PERFORMANCE")

print("API requests:", api_requests)
print("API candidate pairs:", api_candidate_pairs)
print("Cache hits:", cache_hits)

print(
    "Original API latency:",
    json.dumps(
        summary["original_api_latency"],
        indent=4
    )
)

print(
    "Fresh API latency:",
    json.dumps(
        summary["fresh_api_latency"],
        indent=4
    )
)

print(
    "Wall time:",
    round(rerank_wall_seconds, 2),
    "seconds"
)

if question_count == len(questions):

    result_file = RESULT_DIR / "summary.json"

else:

    result_file = (
        RESULT_DIR
        / f"smoke_{question_count}.json"
    )

with open(
    result_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved:", result_file)
print("Cache saved:", CACHE_FILE)
