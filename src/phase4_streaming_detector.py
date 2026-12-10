import os
import json
import glob
from datetime import datetime
from typing import Dict, List, Set

from pymongo import MongoClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import input_file_name

from utils import (
    clean_text,
    make_shingles,
    generate_hash_functions,
    compute_minhash_signature,
    make_lsh_bucket_ids,
    signature_similarity,
)


MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "plagiarism_db"

STREAM_INPUT_DIR = "streaming_input"
CHECKPOINT_DIR = "checkpoints/phase4_streaming_detector"
ALERTS_DIR = "alerts"
ALERTS_FILE = os.path.join(ALERTS_DIR, "plagiarism_alerts.jsonl")

PHASE1_DOC_SHINGLE_IDS = "outputs/phase1_doc_shingle_ids_json/part-*"

K_SHINGLE = 3

# Same Phase 2 configuration
NUM_HASHES = 100
NUM_BANDS = 50
ROWS_PER_BAND = 2

ALERT_THRESHOLD_APPROX = 0.20
ALERT_THRESHOLD_EXACT = 0.15


def load_history_shingles() -> Dict[str, Set[int]]:
    """
    Load historical doc_id -> shingle_ids from Phase 1 output.
    This is used only for exact Jaccard verification on candidate docs.
    """
    history = {}

    for file_path in glob.glob(PHASE1_DOC_SHINGLE_IDS):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                history[row["doc_id"]] = set(int(v) for v in row["shingle_ids"])

    return history


def exact_jaccard(set_a: Set[int], set_b: Set[int]) -> float:
    if not set_a or not set_b:
        return 0.0

    union_size = len(set_a | set_b)

    if union_size == 0:
        return 0.0

    return len(set_a & set_b) / union_size


def load_vocabulary_from_mongo(db) -> Dict[str, int]:
    """
    Load shingle string -> shingle_id from MongoDB.
    Required so streaming documents use the same vocabulary as batch documents.
    """
    vocab = {}

    for row in db.vocabulary.find({}, {"_id": 0, "shingle": 1, "shingle_id": 1}):
        vocab[row["shingle"]] = int(row["shingle_id"])

    return vocab


def get_doc_metadata(db, doc_id: str) -> dict:
    doc = db.documents.find_one({"_id": doc_id}, {"_id": 0})
    return doc or {"doc_id": doc_id}


def process_one_document(
    file_path: str,
    text: str,
    db,
    vocabulary: Dict[str, int],
    history_shingles: Dict[str, Set[int]],
    hash_functions,
):
    """
    Process one streamed document:
    clean -> shingles -> shingle IDs -> MinHash -> LSH buckets -> MongoDB lookup -> alert.
    """
    filename = os.path.basename(file_path.replace("\\", "/"))

    tokens = clean_text(text)
    shingles = sorted(set(make_shingles(tokens, K_SHINGLE)))

    # Use only shingles seen during batch indexing.
    shingle_ids = sorted(
        vocabulary[shingle]
        for shingle in shingles
        if shingle in vocabulary
    )

    if not shingle_ids:
        result = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stream_file": filename,
            "status": "NO_ALERT",
            "reason": "No known shingles found in vocabulary",
            "token_count": len(tokens),
            "known_shingle_count": 0,
            "candidates_count": 0,
        }
        return result

    signature = compute_minhash_signature(shingle_ids, hash_functions)

    bucket_pairs = make_lsh_bucket_ids(
        doc_id=filename,
        signature=signature,
        num_bands=NUM_BANDS,
        rows_per_band=ROWS_PER_BAND,
    )

    bucket_ids = [bucket_id for bucket_id, _ in bucket_pairs]

    # Query MongoDB for matching historical LSH buckets.
    matched_buckets = list(
        db.lsh_buckets.find(
            {"_id": {"$in": bucket_ids}},
            {"_id": 1, "doc_ids": 1}
        )
    )

    candidate_doc_ids = set()

    for bucket in matched_buckets:
        for doc_id in bucket.get("doc_ids", []):
            candidate_doc_ids.add(doc_id)

    candidate_doc_ids = sorted(candidate_doc_ids)

    scored_candidates = []
    incoming_set = set(shingle_ids)

    for candidate_doc_id in candidate_doc_ids:
        historical_signature_doc = db.signatures.find_one(
            {"_id": candidate_doc_id},
            {"_id": 0, "signature": 1}
        )

        if not historical_signature_doc:
            continue

        historical_signature = historical_signature_doc["signature"]

        approx_sim = signature_similarity(signature, historical_signature)

        historical_set = history_shingles.get(candidate_doc_id, set())
        exact_sim = exact_jaccard(incoming_set, historical_set)

        if approx_sim >= ALERT_THRESHOLD_APPROX or exact_sim >= ALERT_THRESHOLD_EXACT:
            metadata = get_doc_metadata(db, candidate_doc_id)

            scored_candidates.append({
                "doc_id": candidate_doc_id,
                "category": metadata.get("category", "unknown"),
                "filename": metadata.get("filename", ""),
                "approx_similarity": round(approx_sim, 4),
                "exact_jaccard_similarity": round(exact_sim, 4),
            })

    scored_candidates.sort(
        key=lambda x: (x["exact_jaccard_similarity"], x["approx_similarity"]),
        reverse=True
    )

    alert = len(scored_candidates) > 0

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stream_file": filename,
        "status": "PLAGIARISM_ALERT" if alert else "NO_ALERT",
        "token_count": len(tokens),
        "stream_shingle_count": len(shingles),
        "known_shingle_count": len(shingle_ids),
        "matched_lsh_buckets": len(matched_buckets),
        "candidates_count": len(candidate_doc_ids),
        "matches_above_threshold": len(scored_candidates),
        "top_matches": scored_candidates[:10],
    }

    return result


def save_alert(result: dict):
    os.makedirs(ALERTS_DIR, exist_ok=True)

    with open(ALERTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def process_batch(batch_df, batch_id: int):
    """
    foreachBatch function called by Spark Structured Streaming.
    """
    print("\n" + "=" * 70)
    print(f"PROCESSING STREAM BATCH: {batch_id}")
    print("=" * 70)

    rows = batch_df.collect()

    if not rows:
        print("No files in this batch.")
        return

    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]

    vocabulary = load_vocabulary_from_mongo(db)
    history_shingles = load_history_shingles()
    hash_functions = generate_hash_functions(NUM_HASHES, seed=42)

    print(f"Loaded vocabulary terms: {len(vocabulary)}")
    print(f"Loaded historical documents for exact Jaccard: {len(history_shingles)}")

    for row in rows:
        file_path = row["file_path"]
        text = row["text"]

        result = process_one_document(
            file_path=file_path,
            text=text,
            db=db,
            vocabulary=vocabulary,
            history_shingles=history_shingles,
            hash_functions=hash_functions,
        )

        save_alert(result)

        print("\nStream file:", result["stream_file"])
        print("Status:", result["status"])
        print("Known shingles:", result.get("known_shingle_count"))
        print("Matched LSH buckets:", result.get("matched_lsh_buckets"))
        print("Candidates:", result.get("candidates_count"))
        print("Matches above threshold:", result.get("matches_above_threshold"))

        if result["status"] == "PLAGIARISM_ALERT":
            print("\nTop matches:")
            for match in result["top_matches"][:5]:
                print(
                    f"- {match['doc_id']} "
                    f"category={match['category']} "
                    f"approx={match['approx_similarity']} "
                    f"exact={match['exact_jaccard_similarity']}"
                )

    client.close()


def main():
    os.makedirs(STREAM_INPUT_DIR, exist_ok=True)
    os.makedirs(ALERTS_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Phase4_RealTime_Plagiarism_Detection")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    print("=" * 70)
    print("PHASE 4: REAL-TIME DETECTION WITH STRUCTURED STREAMING")
    print("=" * 70)
    print(f"Watching folder: {STREAM_INPUT_DIR}")
    print("Copy .txt files into this folder to test streaming.")
    print("Alerts will be saved to:", ALERTS_FILE)

    stream_df = (
        spark.readStream
        .format("text")
        .option("wholetext", "true")
        .load(STREAM_INPUT_DIR)
        .withColumn("file_path", input_file_name())
        .selectExpr("file_path", "value as text")
    )

    query = (
        stream_df.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime="5 seconds")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    main()