"""
strip_to_open_ended.py
======================
Takes the existing generated_questions.json and strips every question
down to open-ended format: just the question stem, no options, no answer,
no explanation. Saves as clean_questions.json.

Run:
    python path_c/strip_to_open_ended.py
"""
import json, re
from pathlib import Path

IN_FILE  = Path(__file__).parent / "generated_questions.json"
OUT_FILE = Path(__file__).parent / "clean_questions.json"


def extract_stem(q: dict) -> str:
    """
    Pull the cleanest question text we can find.
    Tries question_stem first, then falls back to parsing full_question.
    Strips any trailing A) B) C) D) Answer: Explanation: leftovers.
    """
    stem = q.get("question_stem", "").strip()

    # If stem is empty or very short, try parsing full_question
    if len(stem) < 15:
        fq = q.get("full_question", "")
        m  = re.search(r"Question:\s*(.*?)(?=\s*A\)|\s*Answer:|\Z)", fq, re.DOTALL)
        stem = m.group(1).strip() if m else fq[:300].strip()

    # Clean up leftovers that sometimes sneak into the stem
    stem = re.sub(r"\s*A\)\s*.*$", "", stem, flags=re.DOTALL).strip()
    stem = re.sub(r"\s*Answer:\s*.*$", "", stem, flags=re.DOTALL).strip()
    stem = re.sub(r"\s*Explanation:\s*.*$", "", stem, flags=re.DOTALL).strip()

    # Remove leading "Question:" label if present
    stem = re.sub(r"^Question:\s*", "", stem).strip()

    return stem


def main():
    with open(IN_FILE, encoding="utf-8") as f:
        questions = json.load(f)

    print(f"Loaded {len(questions)} questions from {IN_FILE.name}")

    clean = []
    skipped = 0

    for q in questions:
        stem = extract_stem(q)

        if len(stem) < 20:          # skip garbage
            skipped += 1
            continue

        clean.append({
            "skill":         q.get("skill", ""),
            "skill_type":    q.get("skill_type", ""),
            "question_type": "open_ended",   # all questions are open-ended now
            "question":      stem,
            "sympy_verified": q.get("sympy_verified", False),
            "format_verified": q.get("format_verified", False),
            "chunk_id":      q.get("chunk_id"),
            "source":        q.get("source", ""),
            "section_title": q.get("section_title", ""),
        })

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)

    # Summary
    n_sympy  = sum(1 for q in clean if q["sympy_verified"])
    n_format = sum(1 for q in clean if q["format_verified"] and not q["sympy_verified"])
    skills   = sorted(set(q["skill"] for q in clean))

    print(f"\nSaved {len(clean)} clean questions -> {OUT_FILE.name}")
    print(f"  SymPy-verified  : {n_sympy}")
    print(f"  Format-verified : {n_format}")
    print(f"  Skipped (short) : {skipped}")
    print(f"  Skills covered  : {len(skills)}/55")
    print(f"\nSample questions:")
    for q in clean[:5]:
        print(f"  [{q['skill']}]")
        print(f"  {q['question'][:120]}")
        print()


if __name__ == "__main__":
    main()
