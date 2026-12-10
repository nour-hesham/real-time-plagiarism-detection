import os
import re
from typing import List

import nltk
from nltk.corpus import stopwords

import hashlib
import random
from typing import Iterable, Tuple

##########################################################################
################## Phase 1: Text preprocessing utilities #################
##########################################################################

def load_stop_words():
    """
    Load English stopwords from NLTK.

    Stopwords must be installed explicitly before running the pipeline.
    """
    try:
        return set(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "NLTK English stopwords are missing. Run: python -m nltk.downloader stopwords"
        ) from exc


STOP_WORDS = load_stop_words()


def clean_text(text: str) -> List[str]:
    """
    Convert raw document text into clean tokens:
    1. lowercase
    2. keep English alphabetic words only
    3. remove NLTK English stopwords
    4. remove very short tokens
    """
    text = text.lower()

    # Extract alphabetic tokens only.
    # This removes punctuation, digits, symbols, etc.
    tokens = re.findall(r"[a-z]+", text)

    cleaned_tokens = [
        token
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]

    return cleaned_tokens


def make_shingles(tokens: List[str], k: int = 3) -> List[str]:
    """
    Convert a token list into k-shingles.

    Example:
    tokens = ['prime', 'minister', 'visited', 'london']
    k=3 -> ['prime minister visited', 'minister visited london']
    """
    if len(tokens) < k:
        return []

    shingles = [
        " ".join(tokens[i:i + k])
        for i in range(len(tokens) - k + 1)
    ]

    return shingles


def extract_category(path: str) -> str:
    """
    Extract category from BBC path.

    Example:
    file:/C:/SparkProjects/Project/bbc/business/001.txt -> business
    """
    normalized = path.replace("\\", "/")
    parts = normalized.split("/")

    if "bbc" in parts:
        bbc_index = parts.index("bbc")
        if bbc_index + 1 < len(parts):
            return parts[bbc_index + 1]

    return "unknown"


def extract_filename(path: str) -> str:
    """
    Extract filename from path.
    """
    normalized = path.replace("\\", "/")
    return normalized.split("/")[-1]


def make_doc_id(path: str) -> str:
    """
    Create stable document ID from category and filename.

    Example:
    bbc/business/001.txt -> business_001
    """
    category = extract_category(path)
    filename = extract_filename(path)
    name_without_ext = os.path.splitext(filename)[0]

    return f"{category}_{name_without_ext}"


######################################################################
################# Phase 2: MinHash and LSH utilities #################
######################################################################


def stable_hash(value: str) -> int:
    """
    Stable hash function using MD5.

    Python's built-in hash() changes between runs, so we use hashlib
    to make bucket IDs reproducible.
    """
    return int(hashlib.md5(value.encode("utf-8")).hexdigest(), 16)


def generate_hash_functions(num_hashes: int, seed: int = 42):
    """
    Generate deterministic MinHash hash functions.

    Each hash function has the form:
        h(x) = (a*x + b) % PRIME
    """
    random.seed(seed)

    prime = 4294967311  # large prime bigger than 2^32

    hash_functions = []
    for _ in range(num_hashes):
        a = random.randint(1, prime - 1)
        b = random.randint(0, prime - 1)
        hash_functions.append((a, b, prime))

    return hash_functions


def compute_minhash_signature(shingle_ids: Iterable[int], hash_functions) -> list:
    """
    Compute MinHash signature for one document.

    Input:
        shingle_ids: set/list of integer shingle IDs for a document

    Output:
        signature: list of minimum hash values, one per hash function
    """
    shingle_ids = list(shingle_ids)

    if not shingle_ids:
        return []

    signature = []

    for a, b, prime in hash_functions:
        min_hash = min(((a * int(shingle_id) + b) % prime) for shingle_id in shingle_ids)
        signature.append(int(min_hash))

    return signature


def split_signature_into_bands(signature: list, num_bands: int, rows_per_band: int) -> list:
    """
    Split a MinHash signature into LSH bands.

    Output:
        list of (band_index, band_values)
    """
    bands = []

    for band_index in range(num_bands):
        start = band_index * rows_per_band
        end = start + rows_per_band
        band_values = signature[start:end]
        bands.append((band_index, band_values))

    return bands


def make_lsh_bucket_ids(doc_id: str, signature: list, num_bands: int, rows_per_band: int) -> list:
    """
    Generate bucket IDs for one document from its MinHash signature.

    Output:
        [(bucket_id, doc_id), ...]
    """
    buckets = []

    bands = split_signature_into_bands(signature, num_bands, rows_per_band)

    for band_index, band_values in bands:
        band_string = ",".join(str(v) for v in band_values)
        bucket_hash = stable_hash(band_string)
        bucket_id = f"band_{band_index}_bucket_{bucket_hash}"
        buckets.append((bucket_id, doc_id))

    return buckets


def signature_similarity(sig1: list, sig2: list) -> float:
    """
    Approximate Jaccard similarity using MinHash signatures.

    Similarity = fraction of positions where signatures are equal.
    """
    if not sig1 or not sig2:
        return 0.0

    length = min(len(sig1), len(sig2))
    if length == 0:
        return 0.0

    equal_count = sum(1 for i in range(length) if sig1[i] == sig2[i])
    return equal_count / length
