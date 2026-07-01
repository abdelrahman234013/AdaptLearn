#!/usr/bin/env python3
"""
generate_dataset.py
T-CQG training dataset builder — MixOpenStax2X approach.
(Li et al., LAK 2025)

Usage:
    python generate_dataset.py

Env:
    ANTHROPIC_API_KEY must be set before running.
"""

import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── dependency check ─────────────────────────────────────────
_missing = [p for p in ("anthropic", "tqdm") if not __import__("importlib").util.find_spec(p)]
if _missing:
    print(f"Missing packages: {', '.join(_missing)}")
    print("Run: pip install anthropic pandas tqdm")
    sys.exit(1)

from anthropic import Anthropic
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE           = Path(r"C:\Users\bidog\Desktop\GP")
CHUNKS_PATH    = BASE / "AKT-master" / "vector_db" / "openstax_chunks.json"
PROFILES_PATH  = BASE / "AKT-master" / "results" / "weakness_profiles_named.csv"
OUT_DIR        = BASE / "Question-Generation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKILL_CLASS_PATH   = OUT_DIR / "skill_classification.json"
RAW_QUESTIONS_PATH = OUT_DIR / "raw_questions.json"
FAILED_CHUNKS_PATH = OUT_DIR / "failed_chunks.json"
TRAIN_PATH         = OUT_DIR / "train.json"
VAL_PATH           = OUT_DIR / "val.json"
TEST_PATH          = OUT_DIR / "test.json"
SUMMARY_PATH       = OUT_DIR / "dataset_summary.txt"

MODEL      = "claude-sonnet-4-6"
SAVE_EVERY = 50
API_DELAY  = 0.5

# ─────────────────────────────────────────────────────────────
# STEP 1 — SKILL TAXONOMY
# Hardcoded classification per T-CQG paper criteria.
# ─────────────────────────────────────────────────────────────
CALCULATION_SKILLS = {
    "Absolute Value",
    "Addition Whole Numbers",
    "Addition and Subtraction Fractions",
    "Addition and Subtraction Integers",
    "Addition and Subtraction Positive Decimals",
    "Algebraic Solving",
    "Area Circle",
    "Calculations with Similar Figures",
    "Choose an Equation from Given Information",
    "Circumference",
    "Complementary and Supplementary Angles",
    "Conversion of Fraction Decimals Percents",
    "Counting Methods",
    "Divisibility Rules",
    "Division Fractions",
    "Effect of Changing Dimensions of a Shape Prportionally",
    "Equivalent Fractions",
    "Estimation",
    "Exponents",
    "Finding Percents",
    "Least Common Multiple",
    "Mean",
    "Multiplication Fractions",
    "Multiplication and Division Integers",
    "Ordering Integers",
    "Pattern Finding",
    "Percent Discount",
    "Percent Of",
    "Percents",
    "Perimeter of a Polygon",
    "Prime Number",
    "Probability of Two Distinct Events",
    "Probability of a Single Event",
    "Pythagorean Theorem",
    "Range",
    "Rounding",
    "Scientific Notation",
    "Subtraction Whole Numbers",
    "Unit Conversion Within a System",
    "Unit Rate",
}

VISUAL_SKILLS = {
    "Angles on Parallel Lines Cut by a Transversal",
    "Box and Whisker",
    "Circle Graph",
    "Congruence",
    "Histogram as Table or Graph",
    "Interior Angles Figures with More than 3 Sides",
    "Interior Angles Triangle",
    "Nets of 3D Figures",
    "Number Line",
    "Reading a Ruler or Scale",
    "Scale Factor",
    "Scatter Plot",
    "Stem and Leaf Plot",
    "Table",
    "Venn Diagram",
}

# Lowercase keyword substrings → skill mapping.
# Each skill lists section_title keywords that indicate relevance.
# A chunk's section_title is lowercased; if any keyword is a substring, the chunk matches.
SKILL_KEYWORDS: dict[str, list[str]] = {
    # ── CALCULATION ──────────────────────────────────────────
    "Absolute Value": [
        "the integers",
        "introduction to integers",
    ],
    "Addition Whole Numbers": [
        "add whole numbers",
    ],
    "Addition and Subtraction Fractions": [
        "add and subtract fractions with",
        "add and subtract mixed numbers",
    ],
    "Addition and Subtraction Integers": [
        "add integers",
        "subtract integers",
    ],
    "Addition and Subtraction Positive Decimals": [
        "decimal operations",
    ],
    "Algebraic Solving": [
        "solve equations",
        "solving equations using",
    ],
    "Area Circle": [
        "solve geometry applications: circles",
        "measuring area",
    ],
    "Calculations with Similar Figures": [
        "ratios and proportions",
        "use properties of rectangles, triangles, and trapezoids",
    ],
    "Choose an Equation from Given Information": [
        "use a problem solving strategy",
    ],
    "Circumference": [
        "polygons, perimeter, and circumference",
    ],
    "Complementary and Supplementary Angles": [
        "angles",
    ],
    "Conversion of Fraction Decimals Percents": [
        "decimals and fractions",
        "rational and irrational",
        "rational numbers",
    ],
    "Counting Methods": [
        "the multiplication rule for counting",
        "combinations",
        "permutations",
        "probability with permutations",
    ],
    "Divisibility Rules": [
        "find multiples and factors",
        "prime and composite numbers",
        "prime factorization and the",
    ],
    "Division Fractions": [
        "multiply and divide fractions",
        "multiply and divide mixed numbers",
    ],
    "Effect of Changing Dimensions of a Shape Prportionally": [
        "area",
        "use properties of rectangles",
    ],
    "Equivalent Fractions": [
        "visualize fractions",
    ],
    "Estimation": [
        "introduction to whole numbers",
    ],
    "Exponents": [
        "exponents",
        "integer exponents and scientific notation",
        "use multiplication properties of exponents",
    ],
    "Finding Percents": [
        "understand percent",
        "understanding percent",
        "solve general applications of percent",
    ],
    "Least Common Multiple": [
        "prime factorization and the least common multiple",
    ],
    "Mean": [
        "mean, median and mode",
        "measures of the center of the data",
        "skewness and the mean",
        "mean or expected value",
    ],
    "Multiplication Fractions": [
        "multiply and divide fractions",
        "multiply and divide mixed numbers",
    ],
    "Multiplication and Division Integers": [
        "multiply and divide integers",
    ],
    "Ordering Integers": [
        "introduction to integers",
        "the integers",
    ],
    "Pattern Finding": [
        "arithmetic sequences",
        "geometric sequences",
    ],
    "Percent Discount": [
        "solve sales tax, commission, and discount",
        "discounts, markups",
    ],
    "Percent Of": [
        "solve general applications of percent",
        "solve money applications",
    ],
    "Percents": [
        "understand percent",
        "understanding percent",
    ],
    "Perimeter of a Polygon": [
        "polygons, perimeter, and circumference",
        "use properties of rectangles, triangles, and trapezoids",
    ],
    "Prime Number": [
        "prime and composite numbers",
        "prime factorization and the",
    ],
    "Probability of Two Distinct Events": [
        "independent and mutually exclusive events",
        "conditional probability",
        "addition rule for probability",
    ],
    "Probability of a Single Event": [
        "basic concepts of probability",
        "probability topics",
        "tree diagrams, tables, and outcomes",
    ],
    "Pythagorean Theorem": [
        "use properties of angles, triangles, and the pythagorean theorem",
        "right triangle trigonometry",
    ],
    "Range": [
        "range and standard deviation",
        "measures of the spread of the data",
    ],
    "Rounding": [
        "introduction to whole numbers",
    ],
    "Scientific Notation": [
        "scientific notation",
        "integer exponents and scientific notation",
    ],
    "Subtraction Whole Numbers": [
        "subtract whole numbers",
    ],
    "Unit Conversion Within a System": [
        "systems of measurement",
        "the metric system",
        "measuring temperature",
        "measuring weight",
        "measuring volume",
    ],
    "Unit Rate": [
        "ratios and rate",
    ],
    # ── VISUAL ───────────────────────────────────────────────
    "Angles on Parallel Lines Cut by a Transversal": [
        "angles",
    ],
    "Box and Whisker": [
        "box plots",
    ],
    "Circle Graph": [
        "visualizing data",
        "gathering and organizing data",
        "frequency, frequency tables",
    ],
    "Congruence": [
        "triangles",
    ],
    "Histogram as Table or Graph": [
        "histograms, frequency polygons",
    ],
    "Interior Angles Figures with More than 3 Sides": [
        # "angles" was too broad (matched angle classification, not polygon formulas).
        # These sections all contain the (n-2)×180° interior-angle-sum formula:
        "tessellations",                     # chunk 3201 — angle sums at polygon vertices
        "polygons, perimeter, and circumference",  # chunk 3198 — hexagon interior angle exercises
        "right triangle trigonometry",       # chunk 3277 — explicit polygon interior angle formula
    ],
    "Interior Angles Triangle": [
        "use properties of angles, triangles",
        "triangles",
    ],
    "Nets of 3D Figures": [
        "solve geometry applications: volume",
        "volume and surface area",
    ],
    "Number Line": [
        "the integers",
        "introduction to integers",
        "rational numbers",
    ],
    "Reading a Ruler or Scale": [
        "systems of measurement",
        "the metric system",
    ],
    "Scale Factor": [
        "ratios and proportions",
    ],
    "Scatter Plot": [
        "scatter plots",
    ],
    "Stem and Leaf Plot": [
        "stem-and-leaf graphs",
    ],
    "Table": [
        "frequency, frequency tables",
        "descriptive statistics",
        "gathering and organizing data",
    ],
    "Venn Diagram": [
        "tree and venn diagrams",
        "understanding venn diagrams",
    ],
}


# ─────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────

def load_skills(path: Path) -> set[str]:
    skills: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["skill_name"].strip()
            if name and name != "Unknown Skill":
                skills.add(name)
    return skills


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["chunks"]


def is_usable(chunk: dict) -> bool:
    return (
        chunk.get("chunk_type") != "example"
        and chunk.get("word_count", 0) >= 50
    )


def skills_for_chunk(chunk: dict, known_skills: set[str]) -> list[str]:
    """Return every skill whose keywords appear in the chunk's section_title."""
    title = chunk.get("section_title", "").lower()
    return [
        skill
        for skill, keywords in SKILL_KEYWORDS.items()
        if skill in known_skills and any(kw in title for kw in keywords)
    ]


def build_pairs(
    chunks: list[dict],
    known_skills: set[str],
    classification: dict[str, str],
) -> list[tuple[str, dict]]:
    """All (skill, chunk) pairs where skill is calc/visual and chunk is usable."""
    pairs: list[tuple[str, dict]] = []
    for chunk in chunks:
        if not is_usable(chunk):
            continue
        for skill in skills_for_chunk(chunk, known_skills):
            if classification.get(skill) in ("calculation", "visual"):
                pairs.append((skill, chunk))
    return pairs


# ─────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────

_MCQ_SYSTEM = (
    "You are an expert math teacher creating practice questions for middle school students. "
    "Generate precise, unambiguous multiple choice questions based on the given textbook "
    "content and topic. Return ONLY valid JSON, no markdown, no explanation."
)

_OE_SYSTEM = (
    "You are an expert math teacher creating practice questions for middle school students. "
    "Represent all visual data as structured text. Return ONLY valid JSON, no markdown, no explanation."
)


def _mcq_user(skill: str, text: str) -> str:
    return f"""Generate 3 multiple choice math questions about the topic "{skill}" based on this textbook content:

{text}

Requirements:
- Each question directly tests "{skill}"
- Uses specific numbers consistent with the content
- Specifies exact answer format (fraction in lowest terms, whole number, decimal to 2 places, etc.)
- Has exactly one unambiguous correct answer
- Has 3 wrong answers reflecting common student mistakes
- Includes a brief explanation of the correct answer

Return ONLY this JSON array with no other text:
[
  {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A or B or C or D",
    "explanation": "...",
    "skill": "{skill}",
    "question_type": "mcq"
  }}
]"""


def _oe_user(skill: str, text: str) -> str:
    return f"""Generate 3 open-ended math questions about "{skill}" based on this textbook content:

{text}

Requirements:
- Represent visual data as structured text:
  Stem and leaf: "Stem | Leaves" table format
  Histogram: "Range: frequency" format
  Circle graph: "Category: percentage%" format
  Number line: describe positions in text
  Angles/geometry: describe measurements in text
  Tables: plain text rows and columns
- Specify exact answer format (single number, ordered list, specific unit)
- Has exactly one unambiguous correct answer
- Includes a brief explanation

Return ONLY this JSON array with no other text:
[
  {{
    "question": "...",
    "answer": "...",
    "explanation": "...",
    "skill": "{skill}",
    "question_type": "open_ended"
  }}
]"""


def _mcq_retry_user(skill: str) -> str:
    return f"""Generate exactly 3 MCQ questions for the math skill "{skill}".
Return ONLY a valid JSON array:
[
  {{
    "question": "A math question about {skill}",
    "options": {{"A": "choice1", "B": "choice2", "C": "choice3", "D": "choice4"}},
    "answer": "A",
    "explanation": "brief explanation",
    "skill": "{skill}",
    "question_type": "mcq"
  }}
]"""


def _oe_retry_user(skill: str) -> str:
    return f"""Generate exactly 3 open-ended questions for the math skill "{skill}".
Return ONLY a valid JSON array:
[
  {{
    "question": "A math question about {skill}",
    "answer": "correct answer",
    "explanation": "brief explanation",
    "skill": "{skill}",
    "question_type": "open_ended"
  }}
]"""


# ─────────────────────────────────────────────────────────────
# API CALL
# ─────────────────────────────────────────────────────────────

def _call(client: Anthropic, system: str, user: str) -> list[dict]:
    """Call Claude and return a parsed JSON list. Raises on failure."""
    resp = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    raw = resp.content[0].text.strip()
    # strip markdown fences if Claude wraps the response
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    result = json.loads(raw)
    if not isinstance(result, list):
        raise ValueError(f"Expected JSON list, got {type(result).__name__}")
    return result


def generate_questions(
    client: Anthropic,
    skill: str,
    chunk: dict,
    classification: dict[str, str],
) -> tuple[list[dict], str | None]:
    """
    Generate 3 questions for one (skill, chunk) pair.
    Returns (question_list, error_message_or_None).
    Retries once on JSON parse failure.
    """
    q_type    = classification[skill]
    chunk_txt = chunk.get("text", "")

    if q_type == "calculation":
        sys_msg    = _MCQ_SYSTEM
        user_msg   = _mcq_user(skill, chunk_txt)
        retry_user = _mcq_retry_user(skill)
    else:
        sys_msg    = _OE_SYSTEM
        user_msg   = _oe_user(skill, chunk_txt)
        retry_user = _oe_retry_user(skill)

    try:
        return _call(client, sys_msg, user_msg), None
    except Exception as first_err:
        time.sleep(API_DELAY)
        try:
            return _call(client, sys_msg, retry_user), None
        except Exception as retry_err:
            return [], str(retry_err)


# ─────────────────────────────────────────────────────────────
# STEP 1
# ─────────────────────────────────────────────────────────────

def step1_classify(all_skills: set[str]) -> dict[str, str]:
    """Return {skill: 'calculation' | 'visual' | 'skip'}."""
    out: dict[str, str] = {}
    for skill in sorted(all_skills):
        if skill in CALCULATION_SKILLS:
            out[skill] = "calculation"
        elif skill in VISUAL_SKILLS:
            out[skill] = "visual"
        else:
            out[skill] = "skip"
    return out


# ─────────────────────────────────────────────────────────────
# STEP 2
# ─────────────────────────────────────────────────────────────

def _save_checkpoint(questions: list[dict], failed: list[dict]) -> None:
    skills_covered = sorted({q["skill"] for q in questions})
    mcq_n = sum(1 for q in questions if q["question_type"] == "mcq")
    oe_n  = sum(1 for q in questions if q["question_type"] == "open_ended")
    payload = {
        "questions":       questions,
        "total_questions": len(questions),
        "mcq_count":       mcq_n,
        "open_ended_count": oe_n,
        "skills_covered":  skills_covered,
        "chunks_processed": len({(q["skill"], q["chunk_id"]) for q in questions}),
        "chunks_failed":   len(failed),
    }
    with open(RAW_QUESTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(FAILED_CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(failed, f, ensure_ascii=False, indent=2)


def _pack_question(q: dict, chunk: dict, skill: str) -> dict:
    """Build a normalised question record from the API response + chunk metadata."""
    entry: dict = {
        "chunk_id":      chunk.get("chunk_id"),
        "chunk_text":    chunk.get("text", ""),
        "source":        chunk.get("source", ""),
        "section":       str(chunk.get("section", "")),
        "section_title": chunk.get("section_title", ""),
        "skill":         skill,
        "question_type": q.get("question_type", ""),
        "question":      q.get("question", ""),
        "explanation":   q.get("explanation", ""),
    }
    if q.get("question_type") == "mcq":
        entry["options"] = q.get("options", {})
        entry["answer"]  = q.get("answer", "")
    else:
        entry["answer"] = q.get("answer", "")
    return entry


def run_sample(
    client: Anthropic,
    all_pairs: list[tuple[str, dict]],
    classification: dict[str, str],
) -> list[dict]:
    """
    Generate questions for 3 representative pairs:
      1. first calculation pair
      2. first visual pair
      3. any other pair (different chunk from above)
    Returns a flat list of question records.
    """
    calc_pair  = next((p for p in all_pairs if classification[p[0]] == "calculation"), None)
    vis_pair   = next((p for p in all_pairs if classification[p[0]] == "visual"),      None)
    used_ids   = {
        id(calc_pair[1]) if calc_pair else None,
        id(vis_pair[1])  if vis_pair  else None,
    }
    third_pair = next((p for p in all_pairs if id(p[1]) not in used_ids), None)

    sample_pairs = [p for p in [calc_pair, vis_pair, third_pair] if p is not None][:3]

    records: list[dict] = []
    for skill, chunk in sample_pairs:
        qs, err = generate_questions(client, skill, chunk, classification)
        time.sleep(API_DELAY)
        if err:
            print(f"  [sample error] skill={skill}  chunk={chunk.get('chunk_id')}  err={err}")
        else:
            for q in qs:
                records.append(_pack_question(q, chunk, skill))
    return records


def run_full_generation(
    client: Anthropic,
    all_pairs: list[tuple[str, dict]],
    classification: dict[str, str],
) -> tuple[list[dict], list[dict]]:
    """
    Generate questions for every (skill, chunk) pair.
    Resumes automatically if RAW_QUESTIONS_PATH already exists.
    Saves a checkpoint every SAVE_EVERY pairs.
    Returns (questions, failed).
    """
    # ── Resume from checkpoint ──────────────────────────────
    questions: list[dict] = []
    failed:    list[dict] = []
    done_pairs: set[tuple] = set()

    if RAW_QUESTIONS_PATH.exists():
        try:
            with open(RAW_QUESTIONS_PATH, encoding="utf-8") as f:
                saved = json.load(f)
            questions = saved.get("questions", [])
            done_pairs = {(q["skill"], q["chunk_id"]) for q in questions}
            print(f"  Resuming: {len(questions)} existing questions "
                  f"from {len(done_pairs)} (skill, chunk) pairs.")
        except Exception as e:
            print(f"  [warn] Could not load checkpoint: {e}  Starting fresh.")

    if FAILED_CHUNKS_PATH.exists():
        try:
            with open(FAILED_CHUNKS_PATH, encoding="utf-8") as f:
                failed = json.load(f)
        except Exception:
            pass

    # ── Filter already-done pairs ───────────────────────────
    remaining = [
        (s, c) for s, c in all_pairs
        if (s, c.get("chunk_id")) not in done_pairs
    ]
    print(f"  Pairs remaining: {len(remaining)} "
          f"(total {len(all_pairs)}, done {len(done_pairs)})")

    # ── Generate ────────────────────────────────────────────
    processed = 0
    for skill, chunk in tqdm(remaining, desc="Generating", unit="pair"):
        qs, err = generate_questions(client, skill, chunk, classification)
        time.sleep(API_DELAY)

        if err:
            failed.append({
                "chunk_id":      chunk.get("chunk_id"),
                "section_title": chunk.get("section_title", ""),
                "skill":         skill,
                "error":         err,
            })
        else:
            for q in qs:
                questions.append(_pack_question(q, chunk, skill))

        processed += 1
        if processed % SAVE_EVERY == 0:
            _save_checkpoint(questions, failed)
            tqdm.write(
                f"  [checkpoint] {len(questions)} questions saved "
                f"({processed}/{len(remaining)} pairs done)"
            )

    _save_checkpoint(questions, failed)
    return questions, failed


# ─────────────────────────────────────────────────────────────
# STEP 3 — MixOpenStax2X
# ─────────────────────────────────────────────────────────────

def _format_output(q: dict) -> str:
    if q["question_type"] == "mcq":
        opts = q.get("options", {})
        return (
            f"Question: {q['question']}\n"
            f"A) {opts.get('A', '')}\n"
            f"B) {opts.get('B', '')}\n"
            f"C) {opts.get('C', '')}\n"
            f"D) {opts.get('D', '')}\n"
            f"Answer: {q['answer']}\n"
            f"Explanation: {q['explanation']}"
        )
    else:
        return (
            f"Question: {q['question']}\n"
            f"Answer: {q['answer']}\n"
            f"Explanation: {q['explanation']}"
        )


def run_mix(
    questions: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Build MixOpenStax2X training examples and split 80/10/10 by skill.

    For each Q_i (skill S_i, chunk C_i):
      Pick random Q_j where S_j ≠ S_i (chunk C_j)
      Example 1:  input = Topic: S_i \\n Context: C_i \\n\\n C_j \\n Generate question:
      Example 2:  input = Topic: S_i \\n Context: C_j \\n\\n C_i \\n Generate question:
      Both output the formatted Q_i.
    """
    by_skill: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        by_skill[q["skill"]].append(q)

    all_skills = list(by_skill.keys())
    training: list[dict] = []

    for q_i in tqdm(questions, desc="Building MixOpenStax2X", unit="q"):
        s_i = q_i["skill"]
        c_i = q_i.get("chunk_text", "")
        out = _format_output(q_i)

        # Pick a distractor question from a different skill
        other_skills = [s for s in all_skills if s != s_i]
        if not other_skills:
            continue
        s_j = random.choice(other_skills)
        q_j = random.choice(by_skill[s_j])
        c_j = q_j.get("chunk_text", "")

        base_entry = {
            "output":        out,
            "skill":         s_i,
            "question_type": q_i["question_type"],
        }

        # Normal order
        training.append({
            **base_entry,
            "input": f"Topic: {s_i}\nContext: {c_i}\n\n{c_j}\nGenerate question:",
            "source_chunk_ids": [q_i.get("chunk_id"), q_j.get("chunk_id")],
        })
        # Reversed order (the ×2)
        training.append({
            **base_entry,
            "input": f"Topic: {s_i}\nContext: {c_j}\n\n{c_i}\nGenerate question:",
            "source_chunk_ids": [q_j.get("chunk_id"), q_i.get("chunk_id")],
        })

    # Split by skill to avoid data leakage
    random.shuffle(all_skills)
    n          = len(all_skills)
    train_set  = set(all_skills[: int(n * 0.8)])
    val_set    = set(all_skills[int(n * 0.8) : int(n * 0.9)])
    test_set   = set(all_skills[int(n * 0.9) :])

    train = [e for e in training if e["skill"] in train_set]
    val   = [e for e in training if e["skill"] in val_set]
    test  = [e for e in training if e["skill"] in test_set]
    return train, val, test


# ─────────────────────────────────────────────────────────────
# STEP 4 — SUMMARY
# ─────────────────────────────────────────────────────────────

def build_summary(
    questions:      list[dict],
    failed:         list[dict],
    train:          list[dict],
    val:            list[dict],
    test:           list[dict],
    classification: dict[str, str],
) -> str:
    mcq_qs   = [q for q in questions if q["question_type"] == "mcq"]
    oe_qs    = [q for q in questions if q["question_type"] == "open_ended"]
    mcq_skls = sorted({q["skill"] for q in mcq_qs})
    oe_skls  = sorted({q["skill"] for q in oe_qs})
    seen     = {q["skill"] for q in questions}
    active   = [s for s, t in classification.items() if t in ("calculation", "visual")]
    zero_skl = sorted(s for s in active if s not in seen)

    total_examples = len(train) + len(val) + len(test)

    # RTX 3090 estimate for FLAN-T5-Large (~770M params)
    epochs      = 8
    batch_size  = 8
    steps       = (total_examples // batch_size) * epochs
    est_minutes = steps * 0.12 / 60  # ≈ 0.12 s/step on RTX 3090

    # Sample examples for display
    mcq_ex = next((e for e in (train + val + test) if "mcq"       in e["question_type"]), None)
    oe_ex  = next((e for e in (train + val + test) if "open_ended" in e["question_type"]), None)
    mix_ex = next(
        (e for e in (train + val + test)
         if "open_ended" in e["question_type"] and e["skill"] != (mcq_ex["skill"] if mcq_ex else "")),
        None,
    )

    def _trunc(s: str, n: int = 280) -> str:
        return s[:n] + "..." if len(s) > n else s

    lines = [
        "=" * 70,
        "  T-CQG MixOpenStax2X Dataset Summary",
        "=" * 70,
        "",
        f"Raw questions generated : {len(questions)}",
        f"  MCQ (calculation)     : {len(mcq_qs):>5}   skills: {len(mcq_skls)}",
        f"  Open-ended (visual)   : {len(oe_qs):>5}   skills: {len(oe_skls)}",
        f"  Failed chunks         : {len(failed):>5}",
        "",
        f"After MixOpenStax2X (×2): {total_examples} training examples",
        f"  Train : {len(train)}",
        f"  Val   : {len(val)}",
        f"  Test  : {len(test)}",
        "",
        "MCQ skills covered:",
        *[f"  ✓ {s}" for s in mcq_skls],
        "",
        "Open-ended skills covered:",
        *[f"  ✓ {s}" for s in oe_skls],
        "",
    ]

    if zero_skl:
        lines += [
            "⚠  Skills with ZERO questions (check SKILL_KEYWORDS mapping):",
            *[f"  ✗ {s}" for s in zero_skl],
            "",
        ]

    lines += [
        f"Estimated fine-tuning time on RTX 3090 (FLAN-T5-Large ~770M):",
        f"  {total_examples} examples × {epochs} epochs / batch {batch_size} = {steps:,} steps",
        f"  @ ≈ 0.12 s/step  →  ≈ {est_minutes:.0f} minutes",
        "",
    ]

    if mcq_ex:
        lines += [
            "─" * 70,
            "Sample MCQ training example:",
            f"  INPUT : {_trunc(mcq_ex['input'])}",
            f"  OUTPUT: {_trunc(mcq_ex['output'])}",
            "",
        ]
    if oe_ex:
        lines += [
            "─" * 70,
            "Sample open-ended training example:",
            f"  INPUT : {_trunc(oe_ex['input'])}",
            f"  OUTPUT: {_trunc(oe_ex['output'])}",
            "",
        ]
    if mcq_ex and mix_ex:
        lines += [
            "─" * 70,
            "Sample mixed pair (MCQ skill / open-ended skill):",
            f"  MCQ  skill : {mcq_ex['skill']}",
            f"  OE   skill : {mix_ex['skill']}",
            "",
        ]

    lines.append("=" * 70)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "=" * 70)
    print("  T-CQG Dataset Builder — MixOpenStax2X")
    print(f"  Model: {MODEL}")
    print("=" * 70)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\nERROR: ANTHROPIC_API_KEY environment variable is not set.")
        print("Set it with:  set ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    client = Anthropic()

    # ─────────────────────────────────────────────────────────
    # STEP 1 — Classify skills
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 1 — Classify Skills")
    print("─" * 70)

    all_skills    = load_skills(PROFILES_PATH)
    classification = step1_classify(all_skills)

    calc_list = sorted(s for s, t in classification.items() if t == "calculation")
    vis_list  = sorted(s for s, t in classification.items() if t == "visual")
    skip_list = sorted(s for s, t in classification.items() if t == "skip")

    print(f"\n  Loaded {len(all_skills)} unique skills from weakness_profiles_named.csv\n")

    print(f"  CALCULATION  ({len(calc_list)} skills) → MCQ format:")
    for s in calc_list:
        print(f"    [CALC]  {s}")

    print(f"\n  VISUAL  ({len(vis_list)} skills) → open-ended text format:")
    for s in vis_list:
        print(f"    [VIS ]  {s}")

    if skip_list:
        print(f"\n  SKIPPED  ({len(skip_list)} skills — not in taxonomy, no questions generated):")
        for s in skip_list:
            print(f"    [SKIP]  {s}")

    with open(SKILL_CLASS_PATH, "w", encoding="utf-8") as f:
        json.dump(classification, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {SKILL_CLASS_PATH}")

    input(
        "\n  ✋  Please verify the classification above.\n"
        "     Press ENTER to continue to Step 2 (sample generation)..."
    )

    # ─────────────────────────────────────────────────────────
    # STEP 2 — Generate questions
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 2 — Generate Questions via Claude API")
    print("─" * 70)

    chunks    = load_chunks(CHUNKS_PATH)
    all_pairs = build_pairs(chunks, all_skills, classification)

    usable_n = sum(1 for c in chunks if is_usable(c))
    print(f"\n  Total chunks       : {len(chunks)}")
    print(f"  Usable chunks      : {usable_n}  (not example, ≥50 words)")
    print(f"  (skill, chunk) pairs: {len(all_pairs)}")

    # ── Sample (3 pairs) ────────────────────────────────────
    print("\n  Running SAMPLE (3 pairs: 1 calc, 1 visual, 1 mixed)...")
    sample_qs = run_sample(client, all_pairs, classification)

    print(f"\n  Generated {len(sample_qs)} sample questions:\n")
    for i, q in enumerate(sample_qs, 1):
        print(f"  [{i}] Skill     : {q['skill']}")
        print(f"      Type      : {q['question_type'].upper()}")
        print(f"      Section   : {q['section_title']}")
        print(f"      Question  : {q['question']}")
        if q["question_type"] == "mcq":
            for k, v in q.get("options", {}).items():
                print(f"        {k}) {v}")
            print(f"      Answer    : {q['answer']}")
        else:
            print(f"      Answer    : {q['answer']}")
        print(f"      Explanation: {q['explanation']}")
        print()

    input(
        "  ✋  Does the sample quality look good?\n"
        "     Press ENTER to start FULL generation (uses API credits)..."
    )

    # ── Full generation ──────────────────────────────────────
    print("\n  Starting FULL generation.  Progress saves every "
          f"{SAVE_EVERY} pairs to {RAW_QUESTIONS_PATH.name}")

    questions, failed = run_full_generation(client, all_pairs, classification)

    print(f"\n  ✓  {len(questions)} questions generated")
    print(f"  ✓  {len(failed)} chunks failed")
    print(f"  Saved → {RAW_QUESTIONS_PATH}")
    print(f"  Saved → {FAILED_CHUNKS_PATH}")

    if not questions:
        print("\nERROR: No questions were generated. Check API key and logs.")
        sys.exit(1)

    # ─────────────────────────────────────────────────────────
    # STEP 3 — MixOpenStax2X dataset
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 3 — Build MixOpenStax2X Training Dataset")
    print("─" * 70 + "\n")

    random.seed(42)
    train, val, test = run_mix(questions)

    with open(TRAIN_PATH, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open(VAL_PATH, "w", encoding="utf-8") as f:
        json.dump(val, f, ensure_ascii=False, indent=2)
    with open(TEST_PATH, "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    total = len(train) + len(val) + len(test)
    print(f"\n  Total training examples (after ×2): {total}")
    print(f"  Train : {len(train)} → {TRAIN_PATH.name}")
    print(f"  Val   : {len(val)}   → {VAL_PATH.name}")
    print(f"  Test  : {len(test)}  → {TEST_PATH.name}")

    # ─────────────────────────────────────────────────────────
    # STEP 4 — Summary
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("STEP 4 — Final Summary")
    print("─" * 70 + "\n")

    summary = build_summary(questions, failed, train, val, test, classification)
    print(summary)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"  Saved → {SUMMARY_PATH}")
    print("\nDone!  Dataset is ready for FLAN-T5-Large fine-tuning.\n")


if __name__ == "__main__":
    main()
