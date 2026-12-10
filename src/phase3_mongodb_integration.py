import os
import json
import glob
from typing import Dict, Iterable, List

from pymongo import MongoClient, UpdateOne
from pymongo.errors import ServerSelectionTimeoutError


MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "plagiarism_db"

OUTPUTS = {
    "documents": "outputs/phase1_document_index_json",
    "vocabulary": "outputs/phase1_vocabulary_json",
    "signatures": "outputs/phase2_minhash_signatures_json",
    "lsh_buckets": "outputs/phase2_lsh_buckets_json",
    "scored_pairs": "outputs/phase2_scored_pairs_json",
}

BATCH_SIZE = 1000


def iter_json_lines(folder_path: str) -> Iterable[Dict]:
    """
    Read Spark output folder containing part-* files.
    Each line is one JSON object.
    """
    part_files = sorted(glob.glob(os.path.join(folder_path, "part-*")))

    if not part_files:
        raise FileNotFoundError(
            f"No part-* files found in {folder_path}. "
            f"Make sure Phase 1 and Phase 2 completed successfully."
        )

    for file_path in part_files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def chunked(iterable: Iterable[Dict], batch_size: int) -> Iterable[List[Dict]]:
    """
    Split records into batches for efficient MongoDB bulk writes.
    """
    batch = []

    for item in iterable:
        batch.append(item)

        if len(batch) >= batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def extract_band_from_bucket_id(bucket_id: str) -> int:
    """
    bucket_id format:
    band_0_bucket_123456
    """
    try:
        return int(bucket_id.split("_")[1])
    except Exception:
        return -1


def upsert_documents(db):
    """
    Insert/update Phase 1 document metadata.
    """
    collection = db["documents"]
    folder = OUTPUTS["documents"]

    total = 0

    for batch in chunked(iter_json_lines(folder), BATCH_SIZE):
        operations = []

        for row in batch:
            doc_id = row["doc_id"]

            mongo_doc = {
                "_id": doc_id,
                "doc_id": doc_id,
                "category": row["category"],
                "filename": row["filename"],
                "token_count": int(row["token_count"]),
                "shingle_count": int(row["shingle_count"]),
            }

            operations.append(
                UpdateOne(
                    {"_id": doc_id},
                    {"$set": mongo_doc},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)
            total += len(operations)
            print(f"documents inserted/updated: {total}")

    return total


def upsert_vocabulary(db):
    """
    Insert/update Phase 1 vocabulary.
    We use shingle as _id to support fast exact lookup later in streaming.
    """
    collection = db["vocabulary"]
    folder = OUTPUTS["vocabulary"]

    total = 0

    for batch in chunked(iter_json_lines(folder), BATCH_SIZE):
        operations = []

        for row in batch:
            shingle = row["shingle"]

            mongo_doc = {
                "_id": shingle,
                "shingle": shingle,
                "shingle_id": int(row["shingle_id"]),
            }

            operations.append(
                UpdateOne(
                    {"_id": shingle},
                    {"$set": mongo_doc},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)
            total += len(operations)
            print(f"vocabulary inserted/updated: {total}")

    return total


def upsert_signatures(db):
    """
    Insert/update Phase 2 MinHash signatures.
    """
    collection = db["signatures"]
    folder = OUTPUTS["signatures"]

    total = 0

    for batch in chunked(iter_json_lines(folder), BATCH_SIZE):
        operations = []

        for row in batch:
            doc_id = row["doc_id"]

            mongo_doc = {
                "_id": doc_id,
                "doc_id": doc_id,
                "signature": [int(v) for v in row["signature"]],
                "signature_length": len(row["signature"]),
            }

            operations.append(
                UpdateOne(
                    {"_id": doc_id},
                    {"$set": mongo_doc},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)
            total += len(operations)
            print(f"signatures inserted/updated: {total}")

    return total


def upsert_lsh_buckets(db):
    """
    Insert/update Phase 2 LSH buckets.

    This is the most important collection for Phase 4.
    Streaming lookup will query by bucket_id/_id.
    """
    collection = db["lsh_buckets"]
    folder = OUTPUTS["lsh_buckets"]

    total = 0

    for batch in chunked(iter_json_lines(folder), BATCH_SIZE):
        operations = []

        for row in batch:
            bucket_id = row["bucket_id"]
            doc_ids = sorted(set(row["doc_ids"]))

            mongo_doc = {
                "_id": bucket_id,
                "bucket_id": bucket_id,
                "band": extract_band_from_bucket_id(bucket_id),
                "doc_ids": doc_ids,
                "doc_count": len(doc_ids),
            }

            operations.append(
                UpdateOne(
                    {"_id": bucket_id},
                    {"$set": mongo_doc},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)
            total += len(operations)
            print(f"lsh_buckets inserted/updated: {total}")

    return total


def upsert_scored_pairs(db):
    """
    Insert/update candidate pairs that were scored in Phase 2.
    """
    collection = db["scored_pairs"]
    folder = OUTPUTS["scored_pairs"]

    total = 0

    for batch in chunked(iter_json_lines(folder), BATCH_SIZE):
        operations = []

        for row in batch:
            doc_a = row["doc_a"]
            doc_b = row["doc_b"]
            pair_id = f"{doc_a}__{doc_b}"

            mongo_doc = {
                "_id": pair_id,
                "doc_a": doc_a,
                "doc_b": doc_b,
                "approx_similarity": float(row["approx_similarity"]),
                  "exact_jaccard_similarity": float(row.get("exact_jaccard_similarity", 0.0)),
            }

            operations.append(
                UpdateOne(
                    {"_id": pair_id},
                    {"$set": mongo_doc},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)
            total += len(operations)
            print(f"scored_pairs inserted/updated: {total}")

    return total


def create_indexes(db):
    """
    Create indexes for fast lookup and filtering.
    """
    db["documents"].create_index("doc_id")
    db["documents"].create_index("category")

    db["vocabulary"].create_index("shingle_id")
    db["vocabulary"].create_index("shingle")

    db["signatures"].create_index("doc_id")

    # Main streaming lookup index
    db["lsh_buckets"].create_index("bucket_id")
    db["lsh_buckets"].create_index("band")
    db["lsh_buckets"].create_index("doc_count")

    db["scored_pairs"].create_index("doc_a")
    db["scored_pairs"].create_index("doc_b")
    db["scored_pairs"].create_index("approx_similarity")


def print_database_summary(db):
    """
    Print final MongoDB counts and example records.
    """
    print("\n" + "=" * 70)
    print("MONGODB DATABASE SUMMARY")
    print("=" * 70)

    for name in ["documents", "vocabulary", "signatures", "lsh_buckets", "scored_pairs"]:
        count = db[name].count_documents({})
        print(f"{name:15s}: {count}")

    print("\nSample document:")
    print(db["documents"].find_one())

    print("\nSample LSH bucket with candidates:")
    print(db["lsh_buckets"].find_one({"doc_count": {"$gte": 2}}))

    print("\nSample scored pair:")
    print(db["scored_pairs"].find_one())

    print("\nTesting fast bucket lookup:")
    sample_bucket = db["lsh_buckets"].find_one({"doc_count": {"$gte": 2}})

    if sample_bucket:
        bucket_id = sample_bucket["bucket_id"]
        result = db["lsh_buckets"].find_one({"_id": bucket_id})
        print("Lookup bucket_id:", bucket_id)
        print("Matched doc_ids:", result["doc_ids"])
    else:
        print("No candidate bucket found.")


def main():
    print("=" * 70)
    print("PHASE 3: MONGODB NOSQL INTEGRATION")
    print("=" * 70)

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

    try:
        client.admin.command("ping")
    except ServerSelectionTimeoutError:
        print("\nERROR: Cannot connect to MongoDB.")
        print("Make sure MongoDB Community Server is installed and running.")
        print("Try connecting in Compass with:")
        print("mongodb://localhost:27017")
        return

    db = client[DB_NAME]

    print("\nConnected to MongoDB successfully.")
    print(f"Database: {DB_NAME}")

    print("\n[1] Creating indexes...")
    create_indexes(db)
    print("Indexes created.")

    print("\n[2] Loading Phase 1 document metadata...")
    documents_count = upsert_documents(db)

    print("\n[3] Loading Phase 1 vocabulary...")
    vocabulary_count = upsert_vocabulary(db)

    print("\n[4] Loading Phase 2 MinHash signatures...")
    signatures_count = upsert_signatures(db)

    print("\n[5] Loading Phase 2 LSH buckets...")
    buckets_count = upsert_lsh_buckets(db)

    print("\n[6] Loading Phase 2 scored pairs...")
    scored_pairs_count = upsert_scored_pairs(db)

    print("\n[7] Rebuilding indexes after inserts...")
    create_indexes(db)

    print_database_summary(db)

    summary_path = "outputs/phase3_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("PHASE 3 SUMMARY\n")
        f.write("==============================\n")
        f.write(f"MongoDB URI: {MONGO_URI}\n")
        f.write(f"Database: {DB_NAME}\n")
        f.write(f"documents inserted/updated: {documents_count}\n")
        f.write(f"vocabulary inserted/updated: {vocabulary_count}\n")
        f.write(f"signatures inserted/updated: {signatures_count}\n")
        f.write(f"lsh_buckets inserted/updated: {buckets_count}\n")
        f.write(f"scored_pairs inserted/updated: {scored_pairs_count}\n")

    print("\n[8] Phase 3 summary saved:")
    print(summary_path)

    print("\nPHASE 3 COMPLETED SUCCESSFULLY ✅")

    client.close()


if __name__ == "__main__":
    main()