"""
api.py — Weakness-based study recommendation API

Endpoints:
  GET /health                  — check the API is running
  GET /student/{student_id}    — weakness profile for a student (no chunks)
  GET /recommend/{student_id}  — weak skills + recommended textbook chunks

Run:
  python api.py
  then open http://localhost:8000/docs
"""

import os
import json
import re
import math
import pandas as pd
import numpy as np
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pydantic import BaseModel
from collections import defaultdict

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

BASE         = os.path.dirname(os.path.abspath(__file__))
WEAK_CSV     = os.path.join(BASE, "results", "weakness_profiles_named.csv")
RESULTS_JSON = os.path.join(BASE, "vector_db", "retrieval_test_results.json")

BOOK_SLUGS = {
    "prealgebra":   "prealgebra-2e",
    "statistics":   "introductory-statistics-2e",
    "contemporary": "contemporary-mathematics",
}


def confidence_label(score: float) -> str:
    if score >= 5.0:  return "high"
    if score >= 2.0:  return "medium"
    if score >= 0.0:  return "low"
    return "very_low"


def build_source_url(source: str, section: str, section_title: str) -> str:
    """Build the OpenStax URL for a given chunk."""
    import re
    book  = BOOK_SLUGS.get(source, source)
    sec   = section.replace(".", "-")
    slug  = section_title.lower()
    slug  = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug  = re.sub(r"\s+", "-", slug.strip())
    slug  = re.sub(r"-+", "-", slug)
    return f"https://openstax.org/books/{book}/pages/{sec}-{slug}"


profiles_df      = None
retrieval_cache  = None
_uploaded_profiles: dict = {}   # student_id -> {name, weaknesses}

# AKT model constants
AKT_N_QUESTION = 110
AKT_SEQLEN     = 200
_akt_model     = None
_akt_executor  = ThreadPoolExecutor(max_workers=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global profiles_df, retrieval_cache

    print("[startup] Loading data...")
    profiles_df = pd.read_csv(WEAK_CSV, encoding="utf-8")
    profiles_df = profiles_df[profiles_df["is_weak"] == True].copy()

    with open(RESULTS_JSON, encoding="utf-8") as f:
        retrieval_cache = json.load(f)

    print(f"[startup] Ready — {profiles_df['student_id'].nunique()} students, "
          f"{len(retrieval_cache)} skills indexed.")
    yield


app = FastAPI(
    title="AKT Recommendation API",
    description="Returns weak skills and recommended textbook content per student.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_weaknesses(student_id: int) -> list[dict]:
    rows = profiles_df[profiles_df["student_id"] == student_id]
    if rows.empty:
        return []
    return [
        {
            "skill_id":           int(r.skill_id),
            "skill_name":         r.skill_name,
            "avg_mastery_prob":   float(r.avg_mastery_prob),
            "attempt_count":      int(r.attempt_count),
            "recent_avg_mastery": float(r.recent_avg_mastery),
            "early_avg_mastery":  float(r.early_avg_mastery),
        }
        for _, r in rows.sort_values("avg_mastery_prob").iterrows()
    ]


def get_chunks(skill_name: str, top_k: int = 3) -> list[dict]:
    if skill_name == "Unknown Skill":
        return []
    cached = retrieval_cache.get(skill_name)
    if not cached or not cached.get("top_result"):
        return []
    results = cached.get("all_results", [cached["top_result"]])
    return [
        {
            "source":        r.get("source", ""),
            "section":       r.get("section", ""),
            "section_title": r.get("section_title", ""),
            "chunk_type":    r.get("chunk_type", ""),
            "score":         round(float(r.get("score", 0)), 3),
            "confidence":    confidence_label(float(r.get("score", 0))),
            "text":          r.get("text", ""),
            "source_url":    build_source_url(
                                 r.get("source", ""),
                                 r.get("section", ""),
                                 r.get("section_title", "")
                             ),
        }
        for r in results[:top_k]
    ]


@app.get("/health")
def health():
    return {
        "status":          "ok",
        "students_loaded": int(profiles_df["student_id"].nunique()),
        "skills_indexed":  len(retrieval_cache),
    }


@app.get("/student/{student_id}")
def student_profile(student_id: int):
    """Weakness profile for a student — skills only, no textbook chunks."""
    weaknesses = get_weaknesses(student_id)
    if not weaknesses:
        raise HTTPException(404, f"Student {student_id} not found or has no weak skills.")
    return {
        "student_id":       student_id,
        "weak_skill_count": len(weaknesses),
        "weaknesses":       weaknesses,
    }


@app.get("/recommend/{student_id}")
def recommend(student_id: int, top_k: int = 3):
    """
    For each weak skill of a student, return the top_k most relevant
    textbook chunks from OpenStax Prealgebra, Statistics, and Contemporary Mathematics.

    - **top_k**: how many chunks to return per skill (default 3)
    """
    weaknesses = get_weaknesses(student_id)
    if not weaknesses:
        raise HTTPException(404, f"Student {student_id} not found or has no weak skills.")

    recommendations = [
        {
            "skill_id":           skill["skill_id"],
            "skill_name":         skill["skill_name"],
            "avg_mastery_prob":   skill["avg_mastery_prob"],
            "attempt_count":      skill["attempt_count"],
            "recent_avg_mastery": skill["recent_avg_mastery"],
            "early_avg_mastery":  skill["early_avg_mastery"],
            "recommended_chunks": get_chunks(skill["skill_name"], top_k),
        }
        for skill in weaknesses
    ]

    return {
        "student_id":       student_id,
        "weak_skill_count": len(recommendations),
        "recommendations":  recommendations,
    }


# ── AKT inference ─────────────────────────────────────────────────────────────

def _load_akt_model_sync():
    global _akt_model
    import torch
    import sys
    sys.path.insert(0, BASE)
    from akt import AKT
    cfg_path = os.path.join(BASE, "saved_models", "best_model_as2009_config.json")
    pt_path  = os.path.join(BASE, "saved_models", "best_model_as2009.pt")
    with open(cfg_path) as f:
        cfg = json.load(f)
    device = torch.device("cpu")
    model = AKT(
        n_question=cfg['n_question'], n_pid=cfg['n_pid'],
        d_model=cfg['d_model'], n_blocks=cfg['n_blocks'],
        kq_same=cfg['kq_same'], dropout=cfg['dropout'],
        model_type=cfg['model_type'], final_fc_dim=cfg['final_fc_dim'],
        n_heads=cfg['n_heads'], d_ff=cfg['d_ff'], l2=cfg['l2'],
        separate_qa=cfg['separate_qa'],
    ).to(device)
    ckpt = torch.load(pt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.eval()
    _akt_model = model
    print("[akt] Model loaded.")


def _run_akt_inference_sync(df_interactions: pd.DataFrame) -> dict:
    """Parse uploaded interactions, run AKT, return {student_id: weaknesses}."""
    import torch

    global _akt_model
    if _akt_model is None:
        _load_akt_model_sync()

    skill_map_path = os.path.join(BASE, "results", "skill_id_mapping.json")
    with open(skill_map_path) as f:
        skill_map = json.load(f)

    # Group interactions per student into sequences
    students = {}
    for sid, grp in df_interactions.groupby('student_id'):
        name = grp['student_name'].iloc[0] if 'student_name' in grp.columns else f"Student {sid}"
        q_seq  = grp['skill_id'].tolist()
        p_seq  = grp['problem_id'].tolist()
        a_seq  = grp['correct'].tolist()
        students[int(sid)] = {'name': str(name), 'q': q_seq, 'p': p_seq, 'a': a_seq}

    n = len(students)
    q_arr  = np.zeros((n, AKT_SEQLEN), dtype=np.int64)
    qa_arr = np.zeros((n, AKT_SEQLEN), dtype=np.int64)
    p_arr  = np.zeros((n, AKT_SEQLEN), dtype=np.int64)
    sid_list = list(students.keys())

    for i, sid in enumerate(sid_list):
        s = students[sid]
        L = min(len(s['q']), AKT_SEQLEN)
        for j in range(L):
            q_arr[i, j]  = s['q'][j]
            p_arr[i, j]  = s['p'][j]
            qa_arr[i, j] = s['q'][j] + s['a'][j] * AKT_N_QUESTION

    target_np = np.floor((qa_arr - 1) / AKT_N_QUESTION).astype(np.float32)
    q_t   = torch.from_numpy(q_arr).long()
    qa_t  = torch.from_numpy(qa_arr).long()
    tgt_t = torch.from_numpy(target_np).float()
    p_t   = torch.from_numpy(p_arr).long()

    with torch.no_grad():
        _loss, pred, _ct = _akt_model(q_t, qa_t, tgt_t, p_t)

    pred_np = pred.numpy().reshape(n, AKT_SEQLEN)

    # Compute weakness per student
    result = {}
    for i, sid in enumerate(sid_list):
        skill_probs = defaultdict(list)
        for t in range(AKT_SEQLEN):
            skill = int(q_arr[i, t])
            if skill == 0 or target_np[i, t] < -0.9:
                continue
            skill_probs[skill].append(float(pred_np[i, t]))

        weaknesses = []
        for skill_id, probs in skill_probs.items():
            cnt = len(probs)
            avg = float(np.mean(probs))
            if cnt > 3:
                recent   = float(np.mean(probs[-3:]))
                early    = float(np.mean(probs[:-3]))
                not_rec  = recent <= early + 0.1
            else:
                recent = avg; early = 0.0; not_rec = True
            is_weak = avg < 0.5 and cnt >= 3 and not_rec
            if is_weak:
                skill_name = skill_map.get(str(skill_id), "Unknown Skill")
                weaknesses.append({
                    "skill_id":           skill_id,
                    "skill_name":         skill_name,
                    "avg_mastery_prob":   round(avg, 4),
                    "attempt_count":      cnt,
                    "recent_avg_mastery": round(recent, 4),
                    "early_avg_mastery":  round(early, 4),
                })
        weaknesses.sort(key=lambda x: x['avg_mastery_prob'])
        result[sid] = {'name': students[sid]['name'], 'weaknesses': weaknesses}

    return result


FAKE_STUDENT_NAMES = {9001: 'Ahmed', 9002: 'Sara', 9003: 'Omar'}

def _parse_as2009_csv(contents: bytes) -> pd.DataFrame:
    """Parse ASSISTments2009 4-line-per-student CSV into a flat DataFrame."""
    lines = contents.decode('utf-8').splitlines()
    rows = []
    i = 0
    while i + 3 < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        sid  = int(lines[i].strip().split(',')[0])
        pids = [int(x) for x in lines[i+1].strip().split(',') if x.strip()]
        qids = [int(x) for x in lines[i+2].strip().split(',') if x.strip()]
        ans  = [int(x) for x in lines[i+3].strip().split(',') if x.strip()]
        i += 4
        name = FAKE_STUDENT_NAMES.get(sid, f'Student {sid}')
        for p, q, a in zip(pids, qids, ans):
            rows.append({'student_id': sid, 'student_name': name,
                         'problem_id': p, 'skill_id': q, 'correct': a})
    return pd.DataFrame(rows)


@app.post("/upload-students")
async def upload_students(file: UploadFile = File(...)):
    """Upload a CSV (AS2009 format) or Excel file, run AKT inference, return profiles."""
    global _uploaded_profiles
    try:
        contents = await file.read()
        fname = file.filename or ''

        if fname.endswith('.csv') or fname.endswith('.txt'):
            df = _parse_as2009_csv(contents)
        else:
            import io
            df = pd.read_excel(io.BytesIO(contents), sheet_name='Student_Data')
            df['student_id'] = df['student_id'].astype(int)
            df['skill_id']   = df['skill_id'].astype(int)
            df['problem_id'] = df['problem_id'].astype(int)
            df['correct']    = df['correct'].astype(int)

        loop = asyncio.get_event_loop()
        profiles = await loop.run_in_executor(
            _akt_executor, _run_akt_inference_sync, df
        )
        _uploaded_profiles = profiles

        students_out = [
            {"student_id": sid, "name": v['name'], "weak_skill_count": len(v['weaknesses'])}
            for sid, v in profiles.items()
        ]
        return {"students": students_out, "total": len(students_out)}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Upload failed: {e}")


@app.get("/recommend-uploaded/{student_id}")
def recommend_uploaded(student_id: int, top_k: int = 3):
    """Recommend textbook chunks for an uploaded (live-inferred) student."""
    if student_id not in _uploaded_profiles:
        raise HTTPException(404, f"Student {student_id} not found in uploaded data.")

    profile = _uploaded_profiles[student_id]
    recommendations = [
        {**skill, "recommended_chunks": get_chunks(skill["skill_name"], top_k)}
        for skill in profile['weaknesses']
    ]
    return {
        "student_id":       student_id,
        "student_name":     profile['name'],
        "weak_skill_count": len(recommendations),
        "recommendations":  recommendations,
    }


VISUAL_SKILLS = {
    "Angles on Parallel Lines Cut by a Transversal", "Box and Whisker",
    "Circle Graph", "Congruence", "Histogram as Table or Graph",
    "Interior Angles Figures with More than 3 Sides", "Interior Angles Triangle",
    "Nets of 3D Figures", "Number Line", "Reading a Ruler or Scale",
    "Scale Factor", "Scatter Plot", "Stem and Leaf Plot", "Table", "Venn Diagram",
}

HF_MODEL_ID  = "Abdelrahman234013/flan-t5-math-qg-v3"
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
LOCAL_MODEL  = r"C:\Users\bidog\Desktop\Graduation Project\GP\Question-Generation-v3\flan_t5_v3_best_model"

_executor   = ThreadPoolExecutor(max_workers=1)
_qg_model   = None
_qg_tok     = None


def _load_model_sync():
    global _qg_model, _qg_tok
    import torch
    from transformers import T5ForConditionalGeneration, AutoTokenizer
    print("[model] Loading tokenizer …")
    _qg_tok = AutoTokenizer.from_pretrained("google/flan-t5-large")
    print("[model] Loading model weights from local path …")
    _qg_model = T5ForConditionalGeneration.from_pretrained(LOCAL_MODEL)
    _qg_model.eval()
    print("[model] Ready.")


async def _get_model():
    global _qg_model, _qg_tok
    if _qg_model is None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_executor, _load_model_sync)
    return _qg_model, _qg_tok


def _run_inference_sync(prompt: str) -> str:
    import torch
    model, tok = _qg_model, _qg_tok
    enc = tok(prompt, max_length=512, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=200,
            num_beams=4,
            length_penalty=1.2,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tok.decode(out[0], skip_special_tokens=True)


class QuestionRequest(BaseModel):
    skill_name: str
    chunk_text: str


def _build_prompt(skill_name: str, chunk_text: str) -> str:
    if skill_name in VISUAL_SKILLS:
        return (
            f"Topic: {skill_name}\n"
            f"Context: {chunk_text[:800]}\n"
            "Generate one open-ended math question using text-based data. "
            "Do not include any answer.\n"
            "Question:"
        )
    return (
        f"Topic: {skill_name}\n"
        f"Context: {chunk_text[:800]}\n"
        "Generate one math question. "
        "Use specific numbers from the context. "
        "Do not include any answer or options.\n"
        "Question:"
    )


def _extract_question(text: str) -> str:
    text = re.sub(r"^Question:\s*", "", text.strip())
    text = re.split(r"\s+A\)\s|\s+Answer:\s|\s+Explanation:\s", text)[0]
    return text.strip().rstrip("|").strip()


@app.post("/generate-question")
async def generate_question(req: QuestionRequest):
    """Call the HuggingFace Inference API to generate a practice question."""
    prompt = _build_prompt(req.skill_name, req.chunk_text)

    try:
        await _get_model()
        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(_executor, _run_inference_sync, prompt)
    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")

    question = _extract_question(raw)
    if not question:
        raise HTTPException(500, "Model returned an empty question.")
    return {"question": question, "skill_name": req.skill_name}


# ── Serve demo frontend ────────────────────────────────────────────────────────
_demo_dir = os.path.join(BASE, "demo")
if os.path.isdir(_demo_dir):
    app.mount("/demo", StaticFiles(directory=_demo_dir, html=True), name="demo")


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
