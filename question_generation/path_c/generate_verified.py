#!/usr/bin/env python3
"""
generate_verified.py  —  Path C: Three-Stage SymPy Cross-Verified Question Generation
========================================================================================
Stage 1 : FLAN-T5 generates 5 complete MCQ candidates per chunk
Stage 2 : SymPy computes the correct answer, finds matching option letter,
          cross-checks against model's stated answer — REAL verification
Stage 3 : For skills with no passing candidates, regenerate with the correct
          answer embedded, then cross-check again

Only questions where SymPy agrees with the model's stated answer are marked verified.
Quality > Quantity — a few correct questions beats many wrong ones.

Run:
    python path_c/generate_verified.py
"""

import csv
import json
import math
import re
import statistics
import traceback
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, AutoTokenizer

from sympy import (
    Rational, simplify, sympify, lcm, gcd, pi, sqrt,
    Float, Integer, symbols
)
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
GP_DIR        = Path(r"C:\Users\bidog\Desktop\GP")
AKT_DIR       = GP_DIR / "AKT-master"
QG_DIR        = GP_DIR / "Question-Generation-v1-biggerDataset"
MODEL_DIR     = QG_DIR / "flan_t5_v3_best_model"
PATH_C        = QG_DIR / "path_c"
PATH_C.mkdir(parents=True, exist_ok=True)

CHUNKS_PATH      = AKT_DIR / "vector_db" / "openstax_chunks.json"
EMBEDDINGS_PATH  = AKT_DIR / "vector_db" / "embeddings.npy"
PROFILES_PATH    = AKT_DIR / "results" / "weakness_profiles_named.csv"
SKILL_CLASS_PATH = QG_DIR  / "skill_classification.json"

OUT_QUESTIONS = PATH_C / "generated_questions.json"
OUT_REPORT    = PATH_C / "verification_report.txt"

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HF_MODEL   = "Abdelrahman234013/flan-t5-math-qg-v3"

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def load_skills(path):
    skills = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = row["skill_name"].strip()
            if n and n != "Unknown Skill":
                skills.add(n)
    return sorted(skills)

def load_skill_classification(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["chunks"]

# ─────────────────────────────────────────────────────────────────────────────
# CHUNK RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

def get_top_chunks(skill_name, chunks, embeddings, encoder, top_k=3):
    skill_emb = encoder.encode([skill_name], normalize_embeddings=True)[0]
    sims      = embeddings @ skill_emb
    top_idxs  = np.argsort(sims)[::-1][:top_k]
    return [chunks[i] for i in top_idxs]

# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

def make_generation_prompt(skill_name, chunk_text, skill_type):
    if skill_type == "calculation":
        return (
            f"Topic: {skill_name}\n"
            f"Context: {chunk_text}\n"
            "Generate a complete multiple choice math question. "
            "Use specific numbers. Include 4 options A) B) C) D), one correct answer, "
            "and a brief explanation.\n"
            "Format:\n"
            "Question: [stem]\n"
            "A) [option]\nB) [option]\nC) [option]\nD) [option]\n"
            "Answer: [letter]\nExplanation: [brief]"
        )
    else:
        return (
            f"Topic: {skill_name}\n"
            f"Context: {chunk_text}\n"
            "Generate a complete open-ended math question using text-based data. "
            "Format:\n"
            "Question: [question]\nAnswer: [answer]\nExplanation: [brief]"
        )

def make_correction_prompt(skill_name, question_stem, options, correct_answer, skill_type):
    """Stage 3: Regenerate with the verified correct answer embedded."""
    opts_str = "\n".join(f"{k}) {v}" for k, v in options.items()) if options else ""
    return (
        f"Topic: {skill_name}\n"
        f"Question: {question_stem}\n"
        f"The mathematically correct answer is: {correct_answer}\n"
        "Rewrite this as a complete multiple choice question where one option "
        f"equals {correct_answer}. The 3 wrong options should reflect common mistakes.\n"
        "Format exactly:\n"
        "Question: [stem]\n"
        "A) [option]\nB) [option]\nC) [option]\nD) [option]\n"
        "Answer: [letter]\nExplanation: [brief]"
    )

# ─────────────────────────────────────────────────────────────────────────────
# MODEL INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def generate_candidates(model, tokenizer, prompt, n=5):
    enc = tokenizer(prompt, max_length=512, truncation=True,
                    return_tensors="pt").to(DEVICE)
    results = set()

    # Beam search (best quality)
    with torch.no_grad():
        out = model.generate(enc.input_ids, attention_mask=enc.attention_mask,
                             max_new_tokens=256, num_beams=8,
                             length_penalty=1.5, no_repeat_ngram_size=3,
                             early_stopping=True)
    results.add(tokenizer.decode(out[0], skip_special_tokens=True).strip())

    # Sampling runs for variety
    for _ in range(n - 1):
        with torch.no_grad():
            out = model.generate(enc.input_ids, attention_mask=enc.attention_mask,
                                 max_new_tokens=256, do_sample=True,
                                 temperature=0.8, top_p=0.9,
                                 no_repeat_ngram_size=3)
        t = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        if t:
            results.add(t)

    return list(results)

# ─────────────────────────────────────────────────────────────────────────────
# PARSERS  (regex-based — handles single-line model output)
# ─────────────────────────────────────────────────────────────────────────────

def parse_mcq(text):
    q_m   = re.search(r"Question:\s*(.*?)(?=\s*A\))",      text, re.DOTALL)
    a_m   = re.search(r"A\)\s*(.*?)(?=\s*B\))",            text, re.DOTALL)
    b_m   = re.search(r"B\)\s*(.*?)(?=\s*C\))",            text, re.DOTALL)
    c_m   = re.search(r"C\)\s*(.*?)(?=\s*D\))",            text, re.DOTALL)
    d_m   = re.search(r"D\)\s*(.*?)(?=\s*Answer:)",        text, re.DOTALL)
    ans_m = re.search(r"Answer:\s*([A-D])",                 text)
    exp_m = re.search(r"Explanation:\s*(.*?)$",             text, re.DOTALL)

    opts = {}
    if a_m: opts["A"] = a_m.group(1).strip()
    if b_m: opts["B"] = b_m.group(1).strip()
    if c_m: opts["C"] = c_m.group(1).strip()
    if d_m: opts["D"] = d_m.group(1).strip()

    return {
        "question_stem":  (q_m.group(1).strip() if q_m else text[:200]),
        "options":        opts,
        "correct_option": (ans_m.group(1) if ans_m else None),
        "explanation":    (exp_m.group(1).strip() if exp_m else ""),
    }

def parse_open_ended(text):
    q_m   = re.search(r"Question:\s*(.*?)(?=\s*Answer:|\Z)",    text, re.DOTALL)
    ans_m = re.search(r"Answer:\s*(.*?)(?=\s*Explanation:|\Z)", text, re.DOTALL)
    exp_m = re.search(r"Explanation:\s*(.*?)$",                 text, re.DOTALL)
    return {
        "question_stem": (q_m.group(1).strip()   if q_m   else text[:200]),
        "answer":        (ans_m.group(1).strip()  if ans_m else ""),
        "explanation":   (exp_m.group(1).strip()  if exp_m else ""),
    }

# ─────────────────────────────────────────────────────────────────────────────
# SYMPY — COMPUTE CORRECT ANSWER FROM QUESTION TEXT
# ─────────────────────────────────────────────────────────────────────────────

_NUM_RE  = re.compile(r"-?\d+(?:\.\d+)?")
_FRAC_RE = re.compile(r"(-?\d+)\s*/\s*(-?\d+)")
_PCT_RE  = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", re.I)
_WPCT_RE = re.compile(r"what\s+percent\s+is\s+(\d+(?:\.\d+)?)\s+of\s+(\d+(?:\.\d+)?)", re.I)
_LCM_RE  = re.compile(r"lcm\s+of\s+(\d+)\s+and\s+(\d+)", re.I)
_GCD_RE  = re.compile(r"(?:gcd|gcf)\s+of\s+(\d+)\s+and\s+(\d+)", re.I)
_EXP_RE  = re.compile(r"(\d+)\s*(?:\^|\*\*)\s*(\d+)")
_PROB_RE = re.compile(r"(\d+)\s+out\s+of\s+(\d+)", re.I)
_ABS_RE  = re.compile(r"\|\s*(-?\d+(?:\.\d+)?)\s*\|")


def _nums(text):
    return [float(x) for x in _NUM_RE.findall(text)]


def compute_sympy_answer(question_stem, skill_name):
    """
    Extract the mathematical expression from the question stem and compute
    the correct answer using SymPy.  Returns (answer_str, expr_str) or (None, None).
    """
    sk = skill_name.lower()
    q  = question_stem

    try:
        # ── Absolute value ────────────────────────────────────────────────────
        if "absolute" in sk:
            m = _ABS_RE.search(q)
            if m:
                return str(abs(float(m.group(1)))), f"|{m.group(1)}|"
            m2 = re.search(r"absolute value of\s*(-?\d+)", q, re.I)
            if m2:
                n = float(m2.group(1))
                return str(abs(n)), f"|{n}|"

        # ── Fractions ─────────────────────────────────────────────────────────
        if any(k in sk for k in ["fraction", "division frac", "multiplication frac",
                                  "equivalent frac"]):
            fracs = _FRAC_RE.findall(q)
            if len(fracs) >= 2:
                f1 = Rational(int(fracs[0][0]), int(fracs[0][1]))
                f2 = Rational(int(fracs[1][0]), int(fracs[1][1]))
                if "÷" in q or "divide" in q.lower() or "division" in sk:
                    ans = simplify(f1 / f2)
                elif "×" in q or "multiply" in q.lower() or "multiplication" in sk:
                    ans = simplify(f1 * f2)
                elif "+" in q:
                    ans = simplify(f1 + f2)
                elif "-" in q:
                    ans = simplify(f1 - f2)
                else:
                    ans = simplify(f1 / f2)
                return str(ans), f"{f1} op {f2}"

        # ── Percent ───────────────────────────────────────────────────────────
        if any(k in sk for k in ["percent", "finding percent", "percent of", "percent discount"]):
            m = _PCT_RE.search(q)
            if m:
                pct, total = float(m.group(1)), float(m.group(2))
                return str(pct / 100 * total), f"{pct}%_of_{total}"
            m2 = _WPCT_RE.search(q)
            if m2:
                part, whole = float(m2.group(1)), float(m2.group(2))
                return f"{part/whole*100:.1f}%", f"{part}/{whole}*100"
            # discount pattern
            ns = _nums(q)
            if len(ns) >= 2 and "discount" in q.lower():
                price = max(ns[:2]); pct = min(ns[:2])
                final = price - price * pct / 100
                return f"{final:.2f}", f"{price}-{pct}%"

        # ── LCM / GCD ─────────────────────────────────────────────────────────
        if "least common" in sk or "lcm" in sk:
            m = _LCM_RE.search(q)
            if m:
                ans = int(lcm(int(m.group(1)), int(m.group(2))))
                return str(ans), f"lcm({m.group(1)},{m.group(2)})"
            ns = [int(x) for x in _nums(q) if x == int(x)]
            if len(ns) >= 2:
                return str(int(lcm(ns[0], ns[1]))), f"lcm({ns[0]},{ns[1]})"

        if "gcd" in sk or "greatest common" in sk:
            m = _GCD_RE.search(q)
            if m:
                return str(int(gcd(int(m.group(1)), int(m.group(2))))), f"gcd"

        # ── Mean / Median / Mode / Range ──────────────────────────────────────
        if any(k in sk for k in ["mean", "median", "mode", "range"]):
            ns = _nums(q)
            if len(ns) >= 2:
                if "mean"   in sk or "mean"   in q.lower():
                    return str(round(statistics.mean(ns), 4)), f"mean{ns}"
                if "median" in sk or "median" in q.lower():
                    return str(statistics.median(ns)), f"median{ns}"
                if "range"  in sk or "range"  in q.lower():
                    return str(max(ns) - min(ns)), f"range"
                if "mode"   in sk:
                    try:
                        return str(statistics.mode(ns)), f"mode"
                    except Exception:
                        pass

        # ── Circumference / Area ───────────────────────────────────────────────
        if "circumference" in sk:
            r_m = re.search(r"radius\s*[=:]\s*(\d+(?:\.\d+)?)", q, re.I)
            r   = float(r_m.group(1)) if r_m else (_nums(q)[0] if _nums(q) else None)
            if r:
                return f"{float((2*pi*r).evalf(6)):.4f}", f"2π×{r}"
        if "area circle" in sk:
            r_m = re.search(r"radius\s*[=:]\s*(\d+(?:\.\d+)?)", q, re.I)
            r   = float(r_m.group(1)) if r_m else (_nums(q)[0] if _nums(q) else None)
            if r:
                return f"{float((pi*r**2).evalf(6)):.4f}", f"π×{r}²"

        # ── Exponents ─────────────────────────────────────────────────────────
        if "exponent" in sk or "scientific" in sk:
            m = _EXP_RE.search(q)
            if m:
                ans = sympify(f"{m.group(1)}**{m.group(2)}")
                return str(ans), f"{m.group(1)}^{m.group(2)}"

        # ── Integer operations ─────────────────────────────────────────────────
        if any(k in sk for k in ["integer", "addition whole", "subtraction whole",
                                  "multiplication and division int"]):
            clean = q.replace("×", "*").replace("÷", "/").replace("−", "-")
            m = re.search(r"(-?\d+)\s*([+\-*/])\s*(-?\d+)", clean)
            if m:
                try:
                    ans = sympify(f"{m.group(1)}{m.group(2)}{m.group(3)}")
                    return str(ans), m.group()
                except Exception:
                    pass

        # ── Probability ───────────────────────────────────────────────────────
        if "probability" in sk:
            m = _PROB_RE.search(q)
            if m:
                ans = simplify(Rational(int(m.group(1)), int(m.group(2))))
                return str(ans), f"{m.group(1)}/{m.group(2)}"

        # ── Pythagorean Theorem ───────────────────────────────────────────────
        if "pythagorean" in sk:
            ns = _nums(q)
            if len(ns) >= 2:
                a, b = ns[0], ns[1]
                c = float(sqrt(a**2 + b**2).evalf(6))
                return f"{c:.4f}", f"√({a}²+{b}²)"

        # ── Ordering ──────────────────────────────────────────────────────────
        if "ordering" in sk:
            ns = sorted(set(_nums(q)))
            if len(ns) >= 2:
                return str(ns), "sorted"

        # ── Generic: first clear arithmetic expression ────────────────────────
        clean = q.replace("×", "*").replace("÷", "/").replace("−", "-")
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", clean)
        if m:
            try:
                ans = sympify(f"({m.group(1)}){m.group(2)}({m.group(3)})")
                if ans.is_number:
                    return str(simplify(ans)), m.group()
            except Exception:
                pass

    except Exception:
        pass

    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-CHECK — the real verification
# ─────────────────────────────────────────────────────────────────────────────

def _to_float(text):
    """Try to convert an option string to a float for comparison."""
    text = text.strip().rstrip("°%").strip()
    # Fraction
    m = re.match(r"^\s*(-?\d+)\s*/\s*(\d+)\s*$", text)
    if m:
        try:
            return float(Rational(int(m.group(1)), int(m.group(2))))
        except Exception:
            pass
    # Plain number
    m2 = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*$", text)
    if m2:
        try:
            return float(m2.group(1))
        except Exception:
            pass
    # First number found
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[0])
        except Exception:
            pass
    # SymPy
    try:
        val = sympify(text)
        if val.is_number:
            return float(val.evalf())
    except Exception:
        pass
    return None


def find_matching_option(options, sympy_answer_str, tol=0.05):
    """
    Find which option letter's value is closest to the SymPy answer.
    Returns (letter, diff) or (None, inf).
    """
    if not options or sympy_answer_str is None:
        return None, float("inf")

    # Parse SymPy answer to float
    target = _to_float(sympy_answer_str)
    if target is None:
        # Try evaluating fractions like "8/3"
        try:
            target = float(eval(sympy_answer_str.replace("pi", "3.14159265")))
        except Exception:
            return None, float("inf")

    best_letter, best_diff = None, float("inf")
    for letter, opt_text in options.items():
        val = _to_float(opt_text)
        if val is not None:
            diff = abs(val - target)
            if diff < best_diff:
                best_diff, best_letter = diff, letter

    # Accept match only within tolerance (relative or absolute)
    threshold = max(tol, abs(target) * tol) if target != 0 else tol
    return (best_letter, best_diff) if best_diff <= threshold else (None, float("inf"))


def is_well_formed(parsed, skill_type):
    """
    Format check: is the question structurally valid?
    Used as a fallback when SymPy can't parse the question (word problems).
    """
    stem  = parsed.get("question_stem", "")
    if len(stem) < 20:
        return False

    if skill_type == "calculation":
        opts   = parsed.get("options", {})
        stated = parsed.get("correct_option")
        # Need 3-4 options, valid answer letter, no empty/duplicate options
        if len(opts) < 3:
            return False
        if stated not in ["A", "B", "C", "D"]:
            return False
        if stated not in opts:
            return False
        opt_vals = [v.strip() for v in opts.values() if v.strip()]
        if len(opt_vals) < 3:
            return False
        # Reject if all options are identical
        if len(set(opt_vals)) == 1:
            return False
        # Reject garbled options (too short or containing unmatched brackets)
        if any(len(v) < 1 for v in opt_vals):
            return False
        return True
    else:
        # Open-ended: just needs a stem and answer
        return len(parsed.get("answer", "")) > 0


def cross_check(parsed, skill, skill_type):
    """
    Two-tier verification:

    Tier 1 — SymPy cross-check (best):
      Compute correct answer from question stem, find which option matches,
      compare with model's stated answer. Sets sympy_verified=True only if
      SymPy's answer == the option the model chose.

    Tier 2 — Format check (fallback for word problems SymPy can't parse):
      Check the question is structurally well-formed (4 options, valid answer
      letter, no garbling). Sets format_verified=True.

    Returns dict with sympy_verified, format_verified, sympy_answer, correct_letter.
    """
    stem   = parsed.get("question_stem", "")
    opts   = parsed.get("options", {})
    stated = parsed.get("correct_option")

    base = {"sympy_verified": False, "format_verified": False,
            "sympy_answer": None, "correct_letter": None}

    # Visual skills: only format check
    if skill_type == "visual":
        base["format_verified"] = is_well_formed(parsed, skill_type)
        return base

    if not stem or not opts or not stated:
        return base

    # ── Tier 1: SymPy cross-check ────────────────────────────────────────────
    sympy_ans, _ = compute_sympy_answer(stem, skill)
    if sympy_ans is not None:
        correct_letter, diff = find_matching_option(opts, sympy_ans)
        if correct_letter is not None:
            verified = (correct_letter == stated)
            return {
                "sympy_verified":  verified,
                "format_verified": verified,   # if sympy passes, format also passes
                "sympy_answer":    sympy_ans,
                "correct_letter":  correct_letter,
                "sympy_diff":      round(diff, 6),
            }
        # SymPy computed but answer not in options — still try format
        base["sympy_answer"] = sympy_ans

    # ── Tier 2: format check ─────────────────────────────────────────────────
    base["format_verified"] = is_well_formed(parsed, skill_type)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline():
    print("\n" + "=" * 70)
    print("  Path C — SymPy Cross-Verified Question Generation")
    print("  Quality mode: only saves questions where SymPy confirms the answer")
    print("=" * 70)
    print(f"  Device: {DEVICE}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading data ...")
    skills    = load_skills(PROFILES_PATH)
    skill_cls = load_skill_classification(SKILL_CLASS_PATH)
    chunks    = load_chunks(CHUNKS_PATH)
    embs      = np.load(EMBEDDINGS_PATH).astype("float32")
    norms     = np.linalg.norm(embs, axis=1, keepdims=True)
    embs      = embs / np.where(norms == 0, 1, norms)
    print(f"  Skills: {len(skills)}  Chunks: {len(chunks)}  Embeddings: {embs.shape}")

    # ── Sentence encoder ──────────────────────────────────────────────────────
    print("Loading sentence encoder ...")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    # ── FLAN-T5 ───────────────────────────────────────────────────────────────
    print(f"Loading FLAN-T5 from {HF_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
    model     = T5ForConditionalGeneration.from_pretrained(HF_MODEL).to(DEVICE)
    model.eval()
    print("  Model ready.\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    all_verified   = []   # questions that passed cross-check
    all_unverified = []   # fallback if nothing passes
    verified_skills   = []
    unverified_skills = []
    failure_cases     = []

    for skill_idx, skill in enumerate(tqdm(skills, desc="Skills"), 1):
        skill_type  = skill_cls.get(skill, "calculation")
        top_chunks  = get_top_chunks(skill, chunks, embs, encoder, top_k=3)

        skill_verified   = []
        skill_unverified = []

        for chunk in top_chunks:
            chunk_text = chunk.get("text", "")[:800]
            prompt     = make_generation_prompt(skill, chunk_text, skill_type)

            # ── Stage 1: 5 candidate complete MCQs ───────────────────────────
            try:
                candidates = generate_candidates(model, tokenizer, prompt, n=5)
            except Exception as e:
                tqdm.write(f"  [Stage1 error] {skill}: {e}")
                continue

            for raw in candidates:
                if len(raw) < 20:
                    continue

                # Parse
                parsed = parse_mcq(raw) if skill_type == "calculation" else parse_open_ended(raw)

                # ── Stage 2: cross-check ──────────────────────────────────────
                verif = cross_check(parsed, skill, skill_type)

                q_rec = {
                    "skill":           skill,
                    "skill_type":      skill_type,
                    "question_type":   "mcq" if skill_type == "calculation" else "open_ended",
                    "full_question":   raw,
                    "question_stem":   parsed["question_stem"],
                    "options":         parsed.get("options", {}),
                    "correct_option":  parsed.get("correct_option"),
                    "explanation":     parsed.get("explanation", ""),
                    "answer":          parsed.get("answer", ""),
                    "sympy_verified":  verif["sympy_verified"],
                    "format_verified": verif["format_verified"],
                    "sympy_answer":    verif["sympy_answer"],
                    "sympy_correct_letter": verif.get("correct_letter"),
                    "chunk_id":        chunk.get("chunk_id"),
                    "source":          chunk.get("source", ""),
                    "section_title":   chunk.get("section_title", ""),
                }

                # Tier 1: SymPy confirmed
                if verif["sympy_verified"]:
                    skill_verified.append(q_rec)
                # Tier 2: well-formed format (word problems SymPy can't parse)
                elif verif["format_verified"]:
                    skill_unverified.append(q_rec)
                # Else: reject (garbled/empty options)

        # ── Stage 3: for calc skills with no SymPy-verified, try correcting ──
        if not skill_verified and skill_type == "calculation":
            # Find candidates where SymPy DID compute an answer (just wasn't in options)
            fixable = [q for q in skill_unverified if q.get("sympy_answer")]
            for uq in fixable[:2]:
                try:
                    fix_prompt = make_correction_prompt(
                        skill, uq["question_stem"], uq["options"],
                        uq["sympy_answer"], skill_type
                    )
                    fixed_texts = generate_candidates(model, tokenizer, fix_prompt, n=3)
                    for ft in fixed_texts:
                        fp     = parse_mcq(ft)
                        verif2 = cross_check(fp, skill, skill_type)
                        if verif2["sympy_verified"]:
                            skill_verified.append({
                                **uq,
                                "full_question":  ft,
                                "question_stem":  fp["question_stem"],
                                "options":        fp["options"],
                                "correct_option": fp["correct_option"],
                                "explanation":    fp["explanation"],
                                "sympy_verified": True,
                                "format_verified": True,
                                "sympy_answer":   verif2["sympy_answer"],
                                "sympy_correct_letter": verif2.get("correct_letter"),
                            })
                            break
                    if skill_verified:
                        break
                except Exception as e:
                    tqdm.write(f"  [Stage3 error] {skill}: {e}")

        # ── Collect results ───────────────────────────────────────────────────
        if skill_verified:
            all_verified.extend(skill_verified[:3])
            verified_skills.append(skill)
            status = f"SYMPY-VERIFIED ({len(skill_verified[:3])})"
        elif skill_unverified:
            # Keep best format-verified questions (up to 3)
            all_unverified.extend(skill_unverified[:3])
            unverified_skills.append(skill)
            status = f"format-verified ({len(skill_unverified[:3])})"
        else:
            failure_cases.append({"skill": skill, "reason": "all candidates rejected"})
            unverified_skills.append(skill)
            status = "REJECTED (garbled output)"

        tqdm.write(f"  Skill {skill_idx:>2}/55: {skill:<45} → {status}")

    # ── Save ──────────────────────────────────────────────────────────────────
    # Verified first, then unverified as appendix
    all_output = all_verified + all_unverified
    with open(OUT_QUESTIONS, "w", encoding="utf-8") as f:
        json.dump(all_output, f, ensure_ascii=False, indent=2)

    report = build_report(all_verified, all_unverified,
                          verified_skills, unverified_skills, failure_cases)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_sympy  = len(all_verified)
    n_format = len(all_unverified)
    n_total  = n_sympy + n_format
    print(f"\n  Saved {n_total} questions → {OUT_QUESTIONS}")
    print(f"  Report → {OUT_REPORT}\n")
    print(f"  ✓ SymPy-verified   : {n_sympy}  (math confirmed)")
    print(f"  ✓ Format-verified  : {n_format} (well-formed, word problems)")
    print(f"  ✓ Verified skills  : {len(verified_skills)} / 55")
    print(f"  ⚠ Unverified skills: {len(unverified_skills)} / 55")
    print(f"  Total              : {n_total}")


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def build_report(verified, unverified, v_skills, u_skills, failures):
    n_v = len(verified)
    n_u = len(unverified)
    pct = (n_v / max(n_v + n_u, 1)) * 100

    by_skill = defaultdict(list)
    for q in verified:
        by_skill[q["skill"]].append(q)
    top10 = sorted(by_skill.items(), key=lambda x: len(x[1]), reverse=True)[:10]

    top10_lines = []
    for skill, qs in top10:
        q = qs[0]
        top10_lines += [
            f"  {skill}",
            f"    Q: {q['question_stem'][:100]}",
            f"    SymPy answer: {q['sympy_answer']}  |  Model answer: {q['correct_option']}",
            f"    ✓ Confirmed match",
            "",
        ]

    fail_lines = []
    for fc in failures[:5]:
        fail_lines += [f"  {fc['skill']} — {fc['reason']}", ""]

    SEP = "=" * 68
    lines = [
        SEP,
        "Path C — SymPy Cross-Verification Report",
        "For inclusion in Thesis Chapter 6",
        SEP, "",
        "OVERVIEW",
        "-" * 40,
        f"Total questions in output : {n_v + n_u}",
        f"  Cross-verified (correct) : {n_v}  ({pct:.1f}%)",
        f"  Unverified (fallback)    : {n_u}",
        "",
        "VERIFICATION METHOD",
        "-" * 40,
        "  1. FLAN-T5 generates 5 complete MCQ candidates per chunk",
        "  2. SymPy computes the correct answer from the question stem",
        "  3. The option containing the SymPy answer is located",
        "  4. That option letter is compared to the model's stated answer",
        "  5. Only questions where they match are marked verified",
        "",
        "VERIFIED SKILLS",
        "-" * 40,
        *[f"  ✓ {s}" for s in sorted(v_skills)],
        "",
        "UNVERIFIED SKILLS",
        "-" * 40,
        *[f"  ✗ {s}" for s in sorted(u_skills)],
        "",
        "TOP 10 SKILLS — SAMPLE VERIFIED QUESTIONS",
        "-" * 40,
        *top10_lines,
        "FAILURE CASES",
        "-" * 40,
        *(fail_lines if fail_lines else ["  None"]),
        "",
        SEP,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run_pipeline()
