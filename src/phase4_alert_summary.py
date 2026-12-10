import json
import os
from statistics import mean


ALERTS_FILE = "alerts/plagiarism_alerts.jsonl"
SUMMARY_TXT = "alerts/streaming_summary.txt"
SUMMARY_JSON = "alerts/streaming_summary.json"


def load_alerts():
    alerts = []

    if not os.path.exists(ALERTS_FILE):
        raise FileNotFoundError(
            f"{ALERTS_FILE} not found. Run Phase 4 first and copy files into streaming_input."
        )

    with open(ALERTS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(json.loads(line))

    return alerts


def explain_alert(alert):
    """
    Create a human-readable reason for why the file was/was not flagged.
    """
    status = alert.get("status")

    if status == "PLAGIARISM_ALERT":
        top_matches = alert.get("top_matches", [])

        if not top_matches:
            return "Flagged because LSH found candidates, but no detailed top match was stored."

        best = top_matches[0]

        return (
            f"Flagged because it matched {alert.get('matched_lsh_buckets', 0)} LSH buckets, "
            f"produced {alert.get('candidates_count', 0)} candidate document(s), "
            f"and the best match was {best.get('doc_id')} "
            f"with approx_similarity={best.get('approx_similarity')} "
            f"and exact_jaccard_similarity={best.get('exact_jaccard_similarity')}."
        )

    return (
        f"Not flagged because it matched only {alert.get('matched_lsh_buckets', 0)} LSH buckets, "
        f"produced {alert.get('candidates_count', 0)} candidate document(s), "
        f"and no candidate passed the similarity thresholds."
    )


def build_summary(alerts):
    total_files = len(alerts)
    plagiarism_alerts = [a for a in alerts if a.get("status") == "PLAGIARISM_ALERT"]
    no_alerts = [a for a in alerts if a.get("status") != "PLAGIARISM_ALERT"]

    best_approx_scores = []
    best_exact_scores = []

    file_summaries = []

    for alert in alerts:
        top_matches = alert.get("top_matches", [])

        best_match = top_matches[0] if top_matches else None

        if best_match:
            best_approx_scores.append(float(best_match.get("approx_similarity", 0.0)))
            best_exact_scores.append(float(best_match.get("exact_jaccard_similarity", 0.0)))

        file_summary = {
            "stream_file": alert.get("stream_file"),
            "status": alert.get("status"),
            "token_count": alert.get("token_count"),
            "stream_shingle_count": alert.get("stream_shingle_count"),
            "known_shingle_count": alert.get("known_shingle_count"),
            "matched_lsh_buckets": alert.get("matched_lsh_buckets"),
            "candidates_count": alert.get("candidates_count"),
            "matches_above_threshold": alert.get("matches_above_threshold"),
            "best_match": best_match,
            "reason": explain_alert(alert),
        }

        file_summaries.append(file_summary)

    summary = {
        "total_streamed_files": total_files,
        "plagiarism_alert_count": len(plagiarism_alerts),
        "no_alert_count": len(no_alerts),
        "all_files_are_plagiarism_alert": total_files > 0 and len(plagiarism_alerts) == total_files,
        "average_best_approx_similarity": round(mean(best_approx_scores), 4) if best_approx_scores else 0.0,
        "average_best_exact_jaccard_similarity": round(mean(best_exact_scores), 4) if best_exact_scores else 0.0,
        "files": file_summaries,
    }

    return summary


def save_summary(summary):
    os.makedirs("alerts", exist_ok=True)

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("PHASE 4 STREAMING DETECTION SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Total streamed files tested: {summary['total_streamed_files']}\n")
        f.write(f"PLAGIARISM_ALERT files: {summary['plagiarism_alert_count']}\n")
        f.write(f"NO_ALERT files: {summary['no_alert_count']}\n")
        f.write(f"All files are plagiarism alerts: {summary['all_files_are_plagiarism_alert']}\n")
        f.write(f"Average best approximate similarity: {summary['average_best_approx_similarity']}\n")
        f.write(f"Average best exact Jaccard similarity: {summary['average_best_exact_jaccard_similarity']}\n\n")

        f.write("FILE DETAILS\n")
        f.write("=" * 70 + "\n\n")

        for item in summary["files"]:
            f.write(f"File: {item['stream_file']}\n")
            f.write(f"Status: {item['status']}\n")
            f.write(f"Token count: {item['token_count']}\n")
            f.write(f"Stream shingle count: {item['stream_shingle_count']}\n")
            f.write(f"Known shingle count: {item['known_shingle_count']}\n")
            f.write(f"Matched LSH buckets: {item['matched_lsh_buckets']}\n")
            f.write(f"Candidate documents: {item['candidates_count']}\n")
            f.write(f"Matches above threshold: {item['matches_above_threshold']}\n")

            best = item["best_match"]

            if best:
                f.write("Best match:\n")
                f.write(f"  doc_id: {best.get('doc_id')}\n")
                f.write(f"  category: {best.get('category')}\n")
                f.write(f"  filename: {best.get('filename')}\n")
                f.write(f"  approx_similarity: {best.get('approx_similarity')}\n")
                f.write(f"  exact_jaccard_similarity: {best.get('exact_jaccard_similarity')}\n")

            f.write(f"Reason: {item['reason']}\n")
            f.write("-" * 70 + "\n\n")


def main():
    print("=" * 70)
    print("PHASE 4 ALERT SUMMARY")
    print("=" * 70)

    alerts = load_alerts()

    print(f"Loaded alert records: {len(alerts)}")

    summary = build_summary(alerts)

    save_summary(summary)

    print("\nSummary created:")
    print(SUMMARY_TXT)
    print(SUMMARY_JSON)

    print("\nQuick summary:")
    print(f"Total files: {summary['total_streamed_files']}")
    print(f"PLAGIARISM_ALERT: {summary['plagiarism_alert_count']}")
    print(f"NO_ALERT: {summary['no_alert_count']}")
    print(f"All files plagiarism alert: {summary['all_files_are_plagiarism_alert']}")
    print(f"Average best approx similarity: {summary['average_best_approx_similarity']}")
    print(f"Average best exact Jaccard: {summary['average_best_exact_jaccard_similarity']}")

    print("\nPHASE 4 SUMMARY COMPLETED ✅")


if __name__ == "__main__":
    main()