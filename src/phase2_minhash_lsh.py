import os
import json
from itertools import combinations

from pyspark.sql import SparkSession

from utils import (
    generate_hash_functions,
    compute_minhash_signature,
    make_lsh_bucket_ids,
    signature_similarity,
)


INPUT_DOC_SHINGLE_IDS = "outputs/phase1_doc_shingle_ids_json/part-*"
OUTPUT_DIR = "outputs"

NUM_HASHES = 100
NUM_BANDS = 50
ROWS_PER_BAND = 2
APPROX_THRESHOLD = 0.20
EXACT_JACCARD_THRESHOLD = 0.15


def require_new_output(path: str):
    if os.path.lexists(path):
        raise FileExistsError(
            f"Output path already exists: {path}. Preserve it and use an empty output location."
        )


def parse_doc_shingle_json(line: str):
    row = json.loads(line)
    return row["doc_id"], [int(v) for v in row["shingle_ids"]]


def exact_jaccard_similarity(ids_a, ids_b) -> float:
    set_a = set(ids_a)
    set_b = set(ids_b)

    if not set_a and not set_b:
        return 0.0

    union_size = len(set_a | set_b)
    if union_size == 0:
        return 0.0

    return len(set_a & set_b) / union_size


def make_candidate_pairs_from_bucket(bucket_record):
    bucket_id, doc_ids = bucket_record
    unique_doc_ids = sorted(set(doc_ids))

    if len(unique_doc_ids) < 2:
        return []

    return [
        ((doc_a, doc_b), bucket_id)
        for doc_a, doc_b in combinations(unique_doc_ids, 2)
    ]


def main():
    for name in [
        "phase2_minhash_signatures_json",
        "phase2_lsh_buckets_json",
        "phase2_candidate_pairs_json",
        "phase2_scored_pairs_json",
        "phase2_summary.txt",
    ]:
        require_new_output(os.path.join(OUTPUT_DIR, name))

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Phase2_MinHash_LSH_With_Exact_Jaccard")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    sc.addPyFile(os.path.abspath("src/utils.py"))

    print("=" * 70)
    print("PHASE 2: MINHASH + LSH + EXACT JACCARD")
    print("=" * 70)

    raw_lines = sc.textFile(INPUT_DOC_SHINGLE_IDS)
    docs = raw_lines.map(parse_doc_shingle_json).cache()

    total_docs = docs.count()
    print(f"\n[1] Loaded document shingle vectors: {total_docs}")

    if total_docs == 0:
        print("ERROR: Run Phase 1 first.")
        spark.stop()
        return

    print("\n[2] Sample document shingle vectors:")
    for doc_id, shingle_ids in docs.take(3):
        print("-" * 70)
        print("doc_id:", doc_id)
        print("first 20 shingle IDs:", shingle_ids[:20])
        print("shingle count:", len(shingle_ids))

    hash_functions = generate_hash_functions(NUM_HASHES, seed=42)
    broadcast_hash_functions = sc.broadcast(hash_functions)

    signatures = (
        docs
        .map(lambda x: (
            x[0],
            compute_minhash_signature(x[1], broadcast_hash_functions.value)
        ))
        .cache()
    )

    total_signatures = signatures.count()

    print(f"\n[3] MinHash signatures generated: {total_signatures}")
    print(f"Number of hash functions: {NUM_HASHES}")

    print("\n[4] Sample MinHash signatures:")
    for doc_id, signature in signatures.take(3):
        print("-" * 70)
        print("doc_id:", doc_id)
        print("signature length:", len(signature))
        print("first 20 values:", signature[:20])

    bucket_doc_pairs = (
        signatures
        .flatMap(lambda x: make_lsh_bucket_ids(
            doc_id=x[0],
            signature=x[1],
            num_bands=NUM_BANDS,
            rows_per_band=ROWS_PER_BAND
        ))
        .cache()
    )

    total_bucket_doc_pairs = bucket_doc_pairs.count()

    print("\n[5] LSH bucket mapping created")
    print(f"Number of bands: {NUM_BANDS}")
    print(f"Rows per band: {ROWS_PER_BAND}")
    print(f"Total bucket-document pairs: {total_bucket_doc_pairs}")
    print(f"Expected bucket-document pairs = docs * bands = {total_docs * NUM_BANDS}")

    print("\n[6] Sample bucket-document pairs:")
    for bucket_id, doc_id in bucket_doc_pairs.take(5):
        print("-" * 70)
        print("bucket_id:", bucket_id)
        print("doc_id:", doc_id)

    lsh_buckets = (
        bucket_doc_pairs
        .aggregateByKey(
            [],
            lambda acc, value: acc + [value],
            lambda acc1, acc2: acc1 + acc2
        )
        .mapValues(lambda values: sorted(set(values)))
        .cache()
    )

    total_buckets = lsh_buckets.count()

    non_empty_candidate_buckets = (
        lsh_buckets
        .filter(lambda x: len(x[1]) >= 2)
        .cache()
    )

    total_candidate_buckets = non_empty_candidate_buckets.count()

    print("\n[7] LSH buckets reduced by bucket ID")
    print("Total unique buckets:", total_buckets)
    print("Buckets containing >= 2 documents:", total_candidate_buckets)

    print("\n[8] Sample candidate buckets:")
    for bucket_id, doc_ids in non_empty_candidate_buckets.take(5):
        print("-" * 70)
        print("bucket_id:", bucket_id)
        print("doc_count:", len(doc_ids))
        print("doc_ids:", doc_ids[:10])

    candidate_pairs_with_buckets = (
        non_empty_candidate_buckets
        .flatMap(make_candidate_pairs_from_bucket)
        .cache()
    )

    raw_candidate_pair_count = candidate_pairs_with_buckets.count()

    candidate_pairs = (
        candidate_pairs_with_buckets
        .keys()
        .distinct()
        .cache()
    )

    unique_candidate_pair_count = candidate_pairs.count()

    print("\n[9] Candidate pairs generated from LSH buckets only")
    print("Raw candidate pair occurrences:", raw_candidate_pair_count)
    print("Unique candidate pairs:", unique_candidate_pair_count)

    print("\n[10] Sample candidate pairs:")
    for pair in candidate_pairs.take(10):
        print(pair)

    # ------------------------------------------------------------------
    # Score candidate pairs with BOTH:
    # 1. Approximate MinHash similarity
    # 2. Exact Jaccard similarity on original shingle ID sets
    # ------------------------------------------------------------------
    sig_by_doc = signatures.cache()
    shingles_by_doc = docs.cache()

    candidate_by_doc_a = candidate_pairs.map(lambda pair: (pair[0], pair[1]))

    # Get signature A
    pair_with_sig_a = (
        candidate_by_doc_a
        .join(sig_by_doc)
        .map(lambda x: (
            x[1][0],
            (x[0], x[1][1])
        ))
    )

    # Get signature B and calculate approximate similarity
    approx_scored = (
        pair_with_sig_a
        .join(sig_by_doc)
        .map(lambda x: (
            (x[1][0][0], x[0]),
            {
                "doc_a": x[1][0][0],
                "doc_b": x[0],
                "approx_similarity": round(
                    signature_similarity(x[1][0][1], x[1][1]),
                    4
                )
            }
        ))
    )

    # Get shingles A
    pair_with_shingles_a = (
        candidate_by_doc_a
        .join(shingles_by_doc)
        .map(lambda x: (
            x[1][0],
            (x[0], x[1][1])
        ))
    )

    # Get shingles B and calculate exact Jaccard
    exact_scored = (
        pair_with_shingles_a
        .join(shingles_by_doc)
        .map(lambda x: (
            (x[1][0][0], x[0]),
            round(exact_jaccard_similarity(x[1][0][1], x[1][1]), 4)
        ))
    )

    scored_pairs = (
        approx_scored
        .join(exact_scored)
        .map(lambda x: {
            "doc_a": x[1][0]["doc_a"],
            "doc_b": x[1][0]["doc_b"],
            "approx_similarity": x[1][0]["approx_similarity"],
            "exact_jaccard_similarity": x[1][1]
        })
        .filter(lambda row: row["approx_similarity"] >= APPROX_THRESHOLD)
        .filter(lambda row: row["exact_jaccard_similarity"] >= EXACT_JACCARD_THRESHOLD)
        .sortBy(
            lambda row: (row["exact_jaccard_similarity"], row["approx_similarity"]),
            ascending=False
        )
        .cache()
    )

    scored_pair_count = scored_pairs.count()

    print("\n[11] Scored candidate pairs")
    print(f"Approx MinHash threshold: {APPROX_THRESHOLD}")
    print(f"Exact Jaccard threshold: {EXACT_JACCARD_THRESHOLD}")
    print("Pairs above both thresholds:", scored_pair_count)

    print("\n[12] Top similar pairs:")
    top_pairs = scored_pairs.take(20)

    if not top_pairs:
        print("No pairs above both thresholds.")
    else:
        for row in top_pairs:
            print(
                f"{row['doc_a']} <-> {row['doc_b']} "
                f"approx={row['approx_similarity']} "
                f"exact_jaccard={row['exact_jaccard_similarity']}"
            )

    signatures_path = os.path.join(OUTPUT_DIR, "phase2_minhash_signatures_json")
    buckets_path = os.path.join(OUTPUT_DIR, "phase2_lsh_buckets_json")
    candidate_pairs_path = os.path.join(OUTPUT_DIR, "phase2_candidate_pairs_json")
    scored_pairs_path = os.path.join(OUTPUT_DIR, "phase2_scored_pairs_json")

    signatures_json = signatures.map(
        lambda x: json.dumps({
            "doc_id": x[0],
            "signature": [int(v) for v in x[1]]
        }, ensure_ascii=False)
    )

    lsh_buckets_json = lsh_buckets.map(
        lambda x: json.dumps({
            "bucket_id": x[0],
            "doc_ids": x[1],
            "doc_count": len(x[1])
        }, ensure_ascii=False)
    )

    candidate_pairs_json = candidate_pairs.map(
        lambda pair: json.dumps({
            "doc_a": pair[0],
            "doc_b": pair[1]
        }, ensure_ascii=False)
    )

    scored_pairs_json = scored_pairs.map(
        lambda row: json.dumps(row, ensure_ascii=False)
    )

    signatures_json.saveAsTextFile(signatures_path)
    lsh_buckets_json.saveAsTextFile(buckets_path)
    candidate_pairs_json.saveAsTextFile(candidate_pairs_path)
    scored_pairs_json.saveAsTextFile(scored_pairs_path)

    summary_path = os.path.join(OUTPUT_DIR, "phase2_summary.txt")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("PHASE 2 SUMMARY\n")
        f.write("==============================\n")
        f.write(f"Input documents: {total_docs}\n")
        f.write(f"Number of hash functions: {NUM_HASHES}\n")
        f.write(f"Number of LSH bands: {NUM_BANDS}\n")
        f.write(f"Rows per band: {ROWS_PER_BAND}\n")
        f.write(f"Total bucket-document pairs: {total_bucket_doc_pairs}\n")
        f.write(f"Total unique LSH buckets: {total_buckets}\n")
        f.write(f"Candidate buckets >= 2 docs: {total_candidate_buckets}\n")
        f.write(f"Raw candidate pair occurrences: {raw_candidate_pair_count}\n")
        f.write(f"Unique candidate pairs: {unique_candidate_pair_count}\n")
        f.write(f"Approx MinHash threshold: {APPROX_THRESHOLD}\n")
        f.write(f"Exact Jaccard threshold: {EXACT_JACCARD_THRESHOLD}\n")
        f.write(f"Pairs above both thresholds: {scored_pair_count}\n")

    print("\n[13] Phase 2 outputs saved:")
    print(signatures_path)
    print(buckets_path)
    print(candidate_pairs_path)
    print(scored_pairs_path)
    print(summary_path)

    print("\n[14] Final Phase 2 summary:")
    print(f"Documents: {total_docs}")
    print(f"Signatures: {total_signatures}")
    print(f"Unique LSH buckets: {total_buckets}")
    print(f"Candidate buckets: {total_candidate_buckets}")
    print(f"Unique candidate pairs: {unique_candidate_pair_count}")
    print(f"Pairs above both thresholds: {scored_pair_count}")

    print("\nPHASE 2 COMPLETED SUCCESSFULLY ✅")

    spark.stop()


if __name__ == "__main__":
    main()
