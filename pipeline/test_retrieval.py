"""
Retest retrieval on all weak skills using the improved retrieve() function.
Loads the existing FAISS index — does NOT rebuild anything.

Run:  python test_retrieval.py
"""
import json
import pandas as pd
from tqdm import tqdm

# Import everything from the pipeline (artifacts already on disk)
from build_vector_db import load_artifacts, retrieve, RESULTS_FILE, WEAK_CSV

STRONG_THRESHOLD = 2.0
WEAK_THRESHOLD   = -2.0


def main():
    print("\nLoading artifacts ...")
    load_artifacts()
    print("Ready.\n")

    weak_df    = pd.read_csv(WEAK_CSV, encoding="utf-8")
    skill_list = sorted(
        s for s in weak_df["skill_name"].unique()
        if s != "Unknown Skill"
    )

    test_results: dict = {}
    strong, moderate, poor = [], [], []

    for skill in tqdm(skill_list, desc="Testing skills", unit="skill"):
        results = retrieve(skill, top_k=3)
        if not results:
            test_results[skill] = {"top_result": None, "match_quality": "None"}
            poor.append((skill, None))
            continue

        top     = results[0]
        score   = top["score"]
        quality = "Strong" if score >= STRONG_THRESHOLD else (
                  "Moderate" if score >= WEAK_THRESHOLD else "Poor")

        test_results[skill] = {
            "top_result": {
                "source":        top["source"],
                "section":       top["section"],
                "section_title": top["section_title"],
                "chunk_type":    top["chunk_type"],
                "score":         round(score, 4),
                "text":          top["text"],       # full text — no truncation
            },
            "all_results":   [
                {k: v for k, v in r.items() if k != "text"} | {"text": r["text"]}
                for r in results                    # full text — no truncation
            ],
            "match_quality": quality,
        }

        if quality == "Strong":
            strong.append((skill, score))
        elif quality == "Moderate":
            moderate.append((skill, score))
        else:
            poor.append((skill, score))

        safe_title   = top["section_title"].encode("ascii", "replace").decode()
        safe_preview = top["text"][:280].encode("ascii", "replace").decode().replace("\n", " ")
        print(f"\nSkill: \"{skill}\"")
        print(f"  [{score:+.2f}] {top['source']} | {top['section']} | "
              f"{top['chunk_type']} | {safe_title}")
        print(f"  {safe_preview}...")
        print("-" * 64)

    # Save updated results
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {RESULTS_FILE}")

    # ── Summary ──
    print(f"\n{'='*64}")
    print("  RETRIEVAL QUALITY SUMMARY (improved retrieval)")
    print(f"{'='*64}")
    print(f"  Strong   (score >= {STRONG_THRESHOLD}):   {len(strong):>2} skills")
    print(f"  Moderate ({WEAK_THRESHOLD} to {STRONG_THRESHOLD}):  {len(moderate):>2} skills")
    print(f"  Poor     (score < {WEAK_THRESHOLD}):    {len(poor):>2} skills")

    if strong:
        print(f"\n  Strong matches:")
        for s, sc in sorted(strong, key=lambda x: -x[1]):
            print(f"    [{sc:+.2f}] {s}")

    if poor:
        print(f"\n  Poor matches (still needs work):")
        for s, sc in sorted(poor, key=lambda x: (x[1] is None, x[1] or 0)):
            sc_str = f"{sc:+.2f}" if sc is not None else "  N/A"
            print(f"    [{sc_str}] {s}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
