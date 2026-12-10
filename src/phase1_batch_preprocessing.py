import os
from pyspark.sql import SparkSession, Row
from utils import clean_text, make_shingles, extract_category, extract_filename, make_doc_id
import json

BBC_INPUT_PATH = "bbc/*/*.txt"
OUTPUT_DIR = "outputs"
K_SHINGLE = 3


def main():
    output_paths = [
        os.path.join(OUTPUT_DIR, "phase1_document_index_json"),
        os.path.join(OUTPUT_DIR, "phase1_vocabulary_json"),
        os.path.join(OUTPUT_DIR, "phase1_doc_shingle_ids_json"),
        os.path.join(OUTPUT_DIR, "phase1_summary.txt"),
    ]
    existing_paths = [path for path in output_paths if os.path.lexists(path)]
    if existing_paths:
        raise FileExistsError(
            "Output paths already exist. Preserve them and use an empty output location: "
            + ", ".join(existing_paths)
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Phase1_BBC_Batch_Preprocessing")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    sc = spark.sparkContext
    sc.setLogLevel("ERROR")

    # Make utils.py available to Spark Python worker processes
    sc.addPyFile(os.path.abspath("src/utils.py"))

    print("=" * 70)
    print("PHASE 1: BATCH PREPROCESSING")
    print("=" * 70)

    # ----------------------------------------------------------------------
    # 1. Read BBC documents
    # ----------------------------------------------------------------------
    # wholeTextFiles returns:
    # (file_path, full_file_content)
    raw_docs = sc.wholeTextFiles(BBC_INPUT_PATH)

    total_docs = raw_docs.count()

    print(f"\n[1] Raw BBC documents loaded: {total_docs}")

    if total_docs == 0:
        print("\nERROR: No documents found.")
        print("Make sure your folders look like:")
        print("bbc/business/001.txt")
        print("bbc/entertainment/001.txt")
        print("bbc/politics/001.txt")
        print("bbc/sport/001.txt")
        print("bbc/tech/001.txt")
        spark.stop()
        return

    # ----------------------------------------------------------------------
    # 2. Create structured document RDD
    # ----------------------------------------------------------------------
    # Each record:
    # (doc_id, category, filename, raw_text)
    documents = raw_docs.map(
        lambda item: (
            make_doc_id(item[0]),
            extract_category(item[0]),
            extract_filename(item[0]),
            item[1]
        )
    ).cache()

    print("\n[2] Sample raw documents:")
    for doc_id, category, filename, text in documents.take(3):
        print("-" * 70)
        print("doc_id   :", doc_id)
        print("category :", category)
        print("filename :", filename)
        print("preview  :", text[:200].replace("\n", " "))

    # Category counts
    category_counts = (
        documents
        .map(lambda x: (x[1], 1))
        .reduceByKey(lambda a, b: a + b)
        .collect()
    )

    print("\n[3] Documents per category:")
    for category, count in sorted(category_counts):
        print(f"{category:15s} -> {count}")

    # ----------------------------------------------------------------------
    # 3. Clean text
    # ----------------------------------------------------------------------
    # Each record:
    # (doc_id, category, filename, tokens)
    cleaned_docs = documents.map(
        lambda x: (
            x[0],
            x[1],
            x[2],
            clean_text(x[3])
        )
    ).cache()

    print("\n[4] Sample cleaned tokens:")
    for doc_id, category, filename, tokens in cleaned_docs.take(3):
        print("-" * 70)
        print("doc_id:", doc_id)
        print("tokens:", tokens[:30])
        print("token_count:", len(tokens))

    # ----------------------------------------------------------------------
    # 4. Create k-shingles
    # ----------------------------------------------------------------------
    # Each record:
    # (doc_id, category, filename, unique_shingles)
    doc_shingles = cleaned_docs.map(
        lambda x: (
            x[0],
            x[1],
            x[2],
            sorted(set(make_shingles(x[3], K_SHINGLE)))
        )
    ).cache()

    print(f"\n[5] Sample {K_SHINGLE}-shingles:")
    for doc_id, category, filename, shingles in doc_shingles.take(3):
        print("-" * 70)
        print("doc_id:", doc_id)
        print("shingles:", shingles[:10])
        print("unique_shingle_count:", len(shingles))

    # ----------------------------------------------------------------------
    # 5. Build global vocabulary: shingle string -> integer ID
    # ----------------------------------------------------------------------
    # Flatten:
    # (shingle, doc_id)
    shingle_doc_pairs = doc_shingles.flatMap(
        lambda x: [(shingle, x[0]) for shingle in x[3]]
    ).cache()

    total_doc_shingle_pairs = shingle_doc_pairs.count()

    # Global vocabulary:
    # (shingle, shingle_id)
    vocabulary = (
        shingle_doc_pairs
        .keys()
        .distinct()
        .zipWithIndex()
        .map(lambda x: (x[0], int(x[1])))
        .cache()
    )

    vocab_size = vocabulary.count()

    print("\n[6] Global vocabulary created")
    print("Total document-shingle pairs:", total_doc_shingle_pairs)
    print("Vocabulary size:", vocab_size)

    print("\n[7] Sample vocabulary items:")
    for shingle, shingle_id in vocabulary.take(10):
        print(f"{shingle_id:8d} -> {shingle}")

    # ----------------------------------------------------------------------
    # 6. Map every document from shingle strings to shingle integer IDs
    # ----------------------------------------------------------------------
    # shingle_doc_pairs: (shingle, doc_id)
    # vocabulary:         (shingle, shingle_id)
    #
    # Join result:
    # (shingle, (doc_id, shingle_id))
    doc_shingle_ids = (
        shingle_doc_pairs
        .join(vocabulary)
        .map(lambda x: (x[1][0], x[1][1]))
        .aggregateByKey(
            set(),
            lambda acc, value: acc.union({value}),
            lambda acc1, acc2: acc1.union(acc2)
        )
        .mapValues(lambda values: sorted(values))
        .cache()
    )

    print("\n[8] Sample document shingle ID vectors:")
    for doc_id, shingle_ids in doc_shingle_ids.take(3):
        print("-" * 70)
        print("doc_id:", doc_id)
        print("first 20 shingle ids:", shingle_ids[:20])
        print("total ids:", len(shingle_ids))

    # ----------------------------------------------------------------------
    # 7. Save Phase 1 outputs safely as JSON lines
    # ----------------------------------------------------------------------
    print("\n[9] Saving Phase 1 outputs...")

    # Document metadata + counts
    token_counts = cleaned_docs.map(lambda x: (x[0], len(x[3])))
    shingle_counts = doc_shingles.map(lambda x: (x[0], len(x[3])))
    metadata = documents.map(lambda x: (x[0], (x[1], x[2])))

    document_index_json = (
        metadata
        .join(token_counts)
        .map(lambda x: (x[0], x[1][0][0], x[1][0][1], x[1][1]))
        .map(lambda x: (x[0], (x[1], x[2], x[3])))
        .join(shingle_counts)
        .map(lambda x: {
            "doc_id": x[0],
            "category": x[1][0][0],
            "filename": x[1][0][1],
            "token_count": int(x[1][0][2]),
            "shingle_count": int(x[1][1])
        })
        .map(lambda row: json.dumps(row, ensure_ascii=False))
    )

    vocabulary_json = (
        vocabulary
        .map(lambda x: {
            "shingle": x[0],
            "shingle_id": int(x[1])
        })
        .map(lambda row: json.dumps(row, ensure_ascii=False))
    )

    doc_shingle_ids_json = (
        doc_shingle_ids
        .map(lambda x: {
            "doc_id": x[0],
            "shingle_ids": [int(v) for v in x[1]],
            "shingle_id_count": len(x[1])
        })
        .map(lambda row: json.dumps(row, ensure_ascii=False))
    )

    document_index_path = os.path.join(OUTPUT_DIR, "phase1_document_index_json")
    vocabulary_path = os.path.join(OUTPUT_DIR, "phase1_vocabulary_json")
    doc_shingle_ids_path = os.path.join(OUTPUT_DIR, "phase1_doc_shingle_ids_json")

    document_index_json.saveAsTextFile(document_index_path)
    vocabulary_json.saveAsTextFile(vocabulary_path)
    doc_shingle_ids_json.saveAsTextFile(doc_shingle_ids_path)

    # Save summary text file for report/screenshots
    summary_path = os.path.join(OUTPUT_DIR, "phase1_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("PHASE 1 SUMMARY\n")
        f.write("==============================\n")
        f.write(f"BBC input path: {BBC_INPUT_PATH}\n")
        f.write(f"K-shingle size: {K_SHINGLE}\n")
        f.write(f"Total documents: {total_docs}\n")
        f.write(f"Total document-shingle pairs: {total_doc_shingle_pairs}\n")
        f.write(f"Global vocabulary size: {vocab_size}\n")
        f.write("\nDocuments per category:\n")
        for category, count in sorted(category_counts):
            f.write(f"{category}: {count}\n")

    print("\n[10] Phase 1 outputs saved:")
    print(document_index_path)
    print(vocabulary_path)
    print(doc_shingle_ids_path)
    print(summary_path)

    print("\n[11] Final Phase 1 summary:")
    print(f"Documents: {total_docs}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Document-shingle pairs: {total_doc_shingle_pairs}")

    print("\nPHASE 1 COMPLETED SUCCESSFULLY ✅")

    spark.stop()


if __name__ == "__main__":
    main()
