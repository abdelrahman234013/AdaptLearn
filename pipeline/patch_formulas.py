"""
patch_formulas.py

Manually injects missing math formulas into the chunks where the PDF
parser captured blank slots (math was rendered as images in the PDF).

Targets the specific sections where formulas were confirmed missing.
Re-embeds only the patched chunks and rebuilds the FAISS index.

Run AFTER build_vector_db.py has built the PDF index.
"""

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE      = r"C:\Users\bidog\Desktop\AKT-master\vector_db"
JSON_FILE = f"{BASE}\\openstax_chunks.json"
EMB_FILE  = f"{BASE}\\embeddings.npy"
IDX_FILE  = f"{BASE}\\openstax_chunks.index"

# ── Formula patches ───────────────────────────────────────────────────────────
# Each entry matches chunks by section number and injects the formula text.
# Written as plain English so the cross-encoder can match it to student queries.

FORMULA_PATCHES = {
    # Mean — section 5.5 Averages and Probability
    "5.5": {
        "inject": (
            "The formula for the mean (average) is: "
            "mean = (sum of all values) divided by (count of values). "
            "Written as: x-bar = (x1 + x2 + ... + xn) / n. "
            "Add up all the numbers then divide by how many numbers there are."
        ),
        "chunk_types": ["how_to", "subsection"],
    },

    # Absolute Value — section 3.1 Introduction to Integers
    "3.1": {
        "inject": (
            "The absolute value of a number is its distance from zero on the number line. "
            "Formula: |x| = x if x is greater than or equal to 0, "
            "and |x| = -x if x is less than 0. "
            "Examples: |5| = 5, |-5| = 5, |-3| = 3, |0| = 0."
        ),
        "chunk_types": ["subsection"],
    },

    # Exponents — section 2.3 or wherever exponent rules appear
    "2.3": {
        "inject": (
            "An exponent tells you how many times to multiply the base by itself. "
            "Formula: a^n = a x a x a ... (n times). "
            "Examples: 2^3 = 2 x 2 x 2 = 8. 5^2 = 5 x 5 = 25. "
            "Any number to the power of 0 equals 1: a^0 = 1. "
            "Any number to the power of 1 equals itself: a^1 = a."
        ),
        "chunk_types": ["subsection", "section"],
    },

    # Divisibility Rules — section 2.4 Find Multiples and Factors
    "2.4": {
        "inject": (
            "Divisibility rules: "
            "A number is divisible by 2 if its last digit is 0, 2, 4, 6, or 8. "
            "A number is divisible by 3 if the sum of its digits is divisible by 3. "
            "A number is divisible by 5 if its last digit is 0 or 5. "
            "A number is divisible by 10 if its last digit is 0. "
            "A number is divisible by 4 if its last two digits form a number divisible by 4. "
            "A number is divisible by 9 if the sum of its digits is divisible by 9."
        ),
        "chunk_types": ["how_to", "subsection"],
    },

    # Range — section 5.5 Averages and Probability (same section as Mean)
    # (handled alongside Mean above, but add separately for Range queries)

    # LCM — section 2.5 (already scoring well, skip)

    # Circumference — section 9.5
    "9.5": {
        "inject": (
            "Circumference of a circle formula: C = pi x d = 2 x pi x r. "
            "Where d is the diameter and r is the radius. "
            "Using pi approximately equal to 3.14: "
            "C = 3.14 x d or C = 2 x 3.14 x r. "
            "The diameter is twice the radius: d = 2r."
        ),
        "chunk_types": ["how_to", "subsection", "example"],
    },

    # Area of Circle — section 9.5 as well
    # already covered above

    # Pythagorean Theorem — section 9.3
    "9.3": {
        "inject": (
            "The Pythagorean Theorem formula: a^2 + b^2 = c^2. "
            "Where a and b are the two legs of a right triangle "
            "and c is the hypotenuse (the longest side, opposite the right angle). "
            "To find the hypotenuse: c = sqrt(a^2 + b^2). "
            "To find a missing leg: a = sqrt(c^2 - b^2)."
        ),
        "chunk_types": ["how_to", "subsection"],
    },
}


def main():
    print("Loading chunks and embeddings...")
    with open(JSON_FILE, encoding="utf-8") as f:
        db = json.load(f)
    chunks     = db["chunks"]
    embeddings = np.load(EMB_FILE).astype(np.float32)

    print(f"  {len(chunks)} chunks loaded")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    patched_ids = []

    for section, patch in FORMULA_PATCHES.items():
        inject_text  = patch["inject"]
        target_types = set(patch["chunk_types"])

        matches = [
            c for c in chunks
            if c.get("section", "") == section
            and c.get("chunk_type", "") in target_types
        ]

        if not matches:
            print(f"  WARNING: no chunks found for section {section}")
            continue

        for chunk in matches:
            old_text = chunk["text"]
            # Only inject if formula text not already present
            if "formula" in inject_text.lower() and "formula" in old_text.lower():
                # Already has formula language — skip to avoid doubling
                continue
            chunk["text"] = old_text + " " + inject_text
            chunk["word_count"] = len(chunk["text"].split())
            patched_ids.append(chunk["chunk_id"])

        print(f"  Section {section}: patched {len(matches)} chunk(s)")

    if not patched_ids:
        print("No patches applied.")
        return

    print(f"\nRe-embedding {len(patched_ids)} patched chunks...")
    for cid in patched_ids:
        chunk    = chunks[cid]
        new_emb  = model.encode([chunk["text"]], normalize_embeddings=True).astype(np.float32)
        embeddings[cid] = new_emb[0]

    # L2-normalise all embeddings and rebuild FAISS
    print("Rebuilding FAISS index...")
    norms  = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = (embeddings / np.maximum(norms, 1e-10)).astype(np.float32)

    index = faiss.IndexFlatIP(normed.shape[1])
    index.add(normed)

    faiss.write_index(index, IDX_FILE)
    np.save(EMB_FILE, normed)

    db["chunks"] = chunks
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

    print(f"Done. {len(patched_ids)} chunks patched and index rebuilt.")
    print(f"\nPatched chunk IDs: {patched_ids}")
    print("\nRun test_retrieval.py to verify scores improved.")


if __name__ == "__main__":
    main()
