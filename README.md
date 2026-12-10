# Real-time Plagiarism Detection

Finds text overlap between incoming documents and a reference collection of news articles. It uses Apache Spark to build an index, MinHash and locality-sensitive hashing (LSH) to find candidates, and MongoDB to retrieve them during file-based streaming.

## Features

- Cleans English text and represents documents as sets of three-word sequences.
- Searches shared LSH buckets instead of comparing every possible document pair.
- Scores candidates with MinHash agreement and Jaccard similarity.
- Stores reference metadata, signatures and buckets in MongoDB.
- Watches a folder for new text files and writes alerts with matching document IDs and scores.

**Technologies:** Python, PySpark, Spark Structured Streaming, NLTK and PyMongo/MongoDB.

## Saved results

The supplied run used 2,225 BBC news articles across five categories.

| Measure | Saved result |
|---|---:|
| Unique three-word sequences | 417,332 |
| LSH candidate pairs | 289 |
| Pairs passing both batch thresholds | 207 |
| Streaming files | 20 |
| Alerts / non-alerts | 11 / 9 |

See the [batch settings and counts](results/batch_results.json), [pair scores](results/batch_scored_pairs.jsonl) and [streaming results](results/streaming_results.json). These are saved demonstration results, not an accuracy benchmark. An alert indicates text similarity and needs human review.

![MongoDB Compass showing the project's five reference collections and 207 scored pairs](assets/mongodb_collections.png)

*Saved MongoDB Compass capture from the project run.*

## How it works

1. **Preprocess:** lowercase text, keep English alphabetic words, remove stopwords and create unique three-word sequences.
2. **Find candidates:** build 100-value MinHash signatures with seed 42 and divide them into 50 bands of two values.
3. **Store the index:** load document metadata, vocabulary, signatures, buckets and pair scores into MongoDB.
4. **Monitor files:** check incoming documents against the reference index using Spark microbatches with a five-second trigger.

Batch results require MinHash similarity **>= 0.20 and** Jaccard similarity **>= 0.15**. Streaming alerts use **either** threshold. Streaming scores use only sequences found in the reference vocabulary, so they can overstate similarity when incoming text contains new material.

## Setup and usage

You need Python, a Java runtime compatible with your PySpark version, and a running MongoDB server. The code connects to `mongodb://localhost:27017/` and uses `plagiarism_db`. Exact dependency versions from the saved run were not recorded; `requirements.txt` lists the direct dependencies.

Run commands from the repository root. Create a Python environment, then install dependencies and the English stopword data:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader stopwords
```

Obtain the BBC text collection from its [dataset source](http://mlg.ucd.ie/datasets/bbc.html) and place articles under `bbc/<category>/<filename>.txt`, for example `bbc/business/001.txt`. The corpus and classroom stream inputs are not distributed here.

With an empty output location and a fresh `plagiarism_db` database, run:

```powershell
.\.venv\Scripts\python.exe src/phase1_batch_preprocessing.py
.\.venv\Scripts\python.exe src/phase2_minhash_lsh.py
.\.venv\Scripts\python.exe src/phase3_mongodb_integration.py
.\.venv\Scripts\python.exe src/phase4_streaming_detector.py
```

While the detector runs, copy complete `.txt` documents into `streaming_input/`. Results are appended to `alerts/plagiarism_alerts.jsonl`. Stop the detector with Ctrl+C, then summarize the alerts:

```powershell
.\.venv\Scripts\python.exe src/phase4_alert_summary.py
```

Batch jobs refuse to overwrite existing output paths. Preserve prior outputs before starting a fresh run. Keep the vocabulary, signatures, local shingle vectors and MongoDB contents from the same batch run. Streaming checkpoints and appended alerts retain state between starts.

## Limitations

- English word overlap does not reliably detect paraphrases or establish plagiarism.
- No labeled accuracy evaluation or latency benchmark is included. The five-second setting is a processing trigger, not a response-time guarantee.
- Spark uses `local[2]`; streaming batches are collected and processed on the driver. Large-scale deployment has not been demonstrated.

## Credits and data

Implemented by **Nour Hesham** as an individual university project.

BBC article copyright belongs to the BBC. Dataset reference: D. Greene and P. Cunningham, “Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering,” ICML 2006. Obtain and use the dataset under its provider's terms.
