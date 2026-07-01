"""
Two-stage retrieval pipeline for three OpenStax books:
  - Prealgebra 2e
  - Introductory Statistics 2e
  - Contemporary Mathematics (adds Geometry ch.10 + Probability ch.7)

Layer 1  — Structure-aware PDF chunking (font-size driven, all books)
Layer 2  — Cross-section semantic linking (cosine similarity > 0.45)
Layer 3  — FAISS IndexFlatIP (L2-normalised = cosine similarity)
Retrieval — Bi-encoder candidate retrieval + cross-encoder reranking
"""

import os, re, json, math
from datetime import datetime
from collections import Counter

import numpy as np
import faiss
import fitz                                      # PyMuPDF
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm import tqdm
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
BASE        = r"C:\Users\bidog\Desktop\AKT-master"
BOOKS = {
    "prealgebra":   os.path.join(BASE, "books", "prealgebra-2e_-_WEB.pdf"),
    "statistics":   os.path.join(BASE, "books", "introductory-statistics-2e_-_WEB.pdf"),
    "contemporary": os.path.join(BASE, "books", "contemporary-mathematics_-_WEB.pdf"),
}
OUT_DIR      = os.path.join(BASE, "vector_db")
INDEX_FILE   = os.path.join(OUT_DIR, "openstax_chunks.index")
JSON_FILE    = os.path.join(OUT_DIR, "openstax_chunks.json")
EMB_FILE     = os.path.join(OUT_DIR, "embeddings.npy")
RESULTS_FILE = os.path.join(OUT_DIR, "retrieval_test_results.json")
WEAK_CSV     = os.path.join(BASE, "results", "weakness_profiles_named.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# ── config ───────────────────────────────────────────────────────────────────
EMBED_MODEL    = "all-MiniLM-L6-v2"
RERANK_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_WORDS      = 100
MAX_WORDS      = 400
SIM_THRESHOLD  = 0.45
TOP_LINKS      = 3
BI_CANDIDATES  = 20

# Pages containing these strings are exercise/back-matter — skip entirely
SKIP_MARKERS = {
    "Practice Makes Perfect", "Writing Exercises", "Self Check",
    "Everyday Math", "Chapter Review", "Chapter Practice Test",
    "Practice Test", "Key Terms", "Formula Review", "Homework",
    "References", "Solutions", "Answer Key", "Index",
    "Chapter Objectives",          # stats intro pages (no main content)
    "COLLABORATIVE EXERCISE",      # stats group activities
}

# ── helpers ──────────────────────────────────────────────────────────────────

def is_bold(flags: int) -> bool:
    return bool(flags & 16)


def wc(text: str) -> int:
    return len(text.split())


def split_sentences(text: str, max_words: int) -> list[str]:
    """Split text into ≤ max_words parts at sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    parts, buf, buf_wc = [], [], 0
    for s in sentences:
        sw = wc(s)
        if buf_wc + sw > max_words and buf:
            parts.append(" ".join(buf))
            buf, buf_wc = [], 0
        buf.append(s); buf_wc += sw
    if buf:
        parts.append(" ".join(buf))
    return [p for p in parts if p.strip()]


# ── Layer 1: PDF parsing ─────────────────────────────────────────────────────

RE_EXAMPLE   = re.compile(r'^EXAMPLE\s+(\d+)\.(\w+)$', re.I)
RE_FOOTER_A  = re.compile(r'^(\d+)\.(\d+)\s*[•·]\s*(.+?)\s{2,}\d+\s*$')
RE_FOOTER_B  = re.compile(r'^\d+\s{2,}(\d+)\s*[•·]\s*(.+?)\s*$')
RE_SEC_HDR   = re.compile(r'^(\d+)\.(\d+)\s+(.+)$')


def classify_span(size: float, flags: int, text: str) -> str:
    bold = is_bold(flags)
    t    = text.strip()

    if size <= 7.5:
        return "footer"
    if size >= 16:                                  # huge chapter number
        return "skip"
    if size >= 13.0 and bold:
        return "section_header"
    if size >= 11.0 and bold:
        return "subsection_header"
    if size >= 9.0 and bold:
        return "mini_header"
    if bold and RE_EXAMPLE.match(t):
        return "example_start"
    if bold and t == "HOW TO":
        return "howto_start"
    if bold and re.match(r'^TRY IT\s+\d+', t):     # "TRY IT 1.1"
        return "skip_inline"
    if bold and t in ("TRY IT", "BE PREPARED", "MANIPULATIVE MATHEMATICS",
                      "MEDIA", "Solution", "NOTE", "COLLABORATIVE EXERCISE",
                      "SECTION", "Figure"):
        return "skip_inline"
    return "body"


def parse_book(pdf_path: str, source_label: str) -> list[dict]:
    """
    Walk one PDF and return a list of raw segment dicts ready for build_chunks().
    """
    doc = fitz.open(pdf_path)

    cur_chapter       = 0
    cur_section       = ""
    cur_section_title = ""

    raw_segments: list[dict] = []   # {chapter, section, section_title, chunk_type, text_parts}

    buf_type  = "section"
    buf_parts: list[str] = []

    def flush(ctype=None):
        if buf_parts:
            raw_segments.append({
                "source":        source_label,
                "chapter":       cur_chapter,
                "section":       cur_section,
                "section_title": cur_section_title,
                "chunk_type":    ctype or buf_type,
                "text_parts":    list(buf_parts),
            })
        buf_parts.clear()

    for pg_idx in tqdm(range(len(doc)),
                       desc=f"  Parsing {source_label}", unit="pg", leave=False):
        page   = doc[pg_idx]
        pdict  = page.get_text("dict")
        lines: list[list[tuple]] = []   # list of lines; each line = list of (size, flags, text)

        for block in pdict["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans_in_line = []
                for span in line.get("spans", []):
                    t = span["text"].strip()
                    if t:
                        spans_in_line.append(
                            (round(span["size"], 1), span["flags"], t)
                        )
                if spans_in_line:
                    lines.append(spans_in_line)

        # ── detect section from footer ──
        for line_spans in lines:
            for size, flags, txt in line_spans:
                if size <= 7.5:
                    m = RE_FOOTER_A.match(txt)
                    if m:
                        cur_section       = f"{m.group(1)}.{m.group(2)}"
                        cur_section_title = m.group(3).strip()
                        try:
                            cur_chapter = int(m.group(1))
                        except ValueError:
                            pass

        # ── decide if this page is back-matter / exercises ──
        flat_text = " ".join(
            txt
            for ls in lines
            for sz, fl, txt in ls
            if sz > 7.5
        )
        if any(marker in flat_text for marker in SKIP_MARKERS):
            continue

        # ── process spans ──
        for line_spans in lines:
            for size, flags, txt in line_spans:
                stype = classify_span(size, flags, txt)

                if stype in ("footer", "skip", "skip_inline"):
                    continue

                elif stype == "section_header":
                    flush()
                    buf_type = "section"
                    m = RE_SEC_HDR.match(txt)
                    if m:
                        cur_section       = f"{m.group(1)}.{m.group(2)}"
                        cur_section_title = m.group(3).strip()
                        try:
                            cur_chapter = int(m.group(1))
                        except ValueError:
                            pass
                    else:
                        # plain chapter-level title like "Introduction"
                        m2 = re.match(r'^(\d+)\s+(.*)', txt)
                        if m2:
                            try:
                                cur_chapter = int(m2.group(1))
                            except ValueError:
                                pass
                    buf_parts.append(txt)

                elif stype == "subsection_header":
                    flush()
                    buf_type = "subsection"
                    buf_parts.append(txt)

                elif stype == "mini_header":
                    buf_parts.append(txt)

                elif stype == "howto_start":
                    flush()
                    buf_type = "how_to"
                    buf_parts.append("HOW TO")

                elif stype == "example_start":
                    flush()
                    buf_type = "example"
                    buf_parts.append(txt)

                else:   # body
                    buf_parts.append(txt)

    flush()
    doc.close()
    return raw_segments


def build_chunks(raw_segs: list[dict], start_id: int = 0) -> list[dict]:
    """
    Convert raw segments (text_parts lists) into final chunk dicts,
    applying min / max word-count rules.
    """
    chunks  = []
    cid     = start_id
    pending = None          # small chunk waiting to merge

    for seg in raw_segs:
        text = re.sub(r'\s+', ' ', " ".join(seg["text_parts"])).strip()
        if not text or wc(text) < 20:
            continue

        meta = {
            "source":        seg["source"],
            "chapter":       seg["chapter"],
            "section":       seg["section"],
            "section_title": seg["section_title"],
            "chunk_type":    seg["chunk_type"],
        }

        word_cnt = wc(text)

        # too small — hold for merge
        if word_cnt < MIN_WORDS:
            if pending is not None:
                merged      = pending["text"] + " " + text
                pending["text"]       = merged
                pending["word_count"] = wc(merged)
                if pending["word_count"] >= MIN_WORDS:
                    pending["chunk_id"] = cid; cid += 1
                    chunks.append(pending); pending = None
            else:
                pending = {**meta, "text": text, "word_count": word_cnt,
                           "semantic_links": []}
            continue

        # flush any pending before a normal chunk
        if pending is not None:
            pending["chunk_id"] = cid; cid += 1
            chunks.append(pending); pending = None

        # too large — split at sentence boundary
        if word_cnt > MAX_WORDS:
            parts = split_sentences(text, MAX_WORDS)
            for part in parts:
                pwc = wc(part)
                if pwc < 20:
                    continue
                if pwc < MIN_WORDS and chunks:
                    prev = chunks[-1]
                    if prev["section"] == meta["section"]:
                        prev["text"]       += " " + part
                        prev["word_count"]  = wc(prev["text"])
                        continue
                chunks.append({**meta, "chunk_id": cid, "text": part,
                                "word_count": pwc, "semantic_links": []})
                cid += 1
        else:
            chunks.append({**meta, "chunk_id": cid, "text": text,
                            "word_count": word_cnt, "semantic_links": []})
            cid += 1

    if pending is not None:
        pending["chunk_id"] = cid
        chunks.append(pending)

    return chunks


# ── Layer 2: semantic linking ─────────────────────────────────────────────────

def build_semantic_links(chunks: list[dict], embeddings: np.ndarray) -> list[dict]:
    n = len(chunks)
    # Full cosine-similarity matrix  (embeddings already L2-normed)
    sim_mat = embeddings @ embeddings.T          # shape (n, n)

    for i in tqdm(range(n), desc="  Building semantic links", unit="chunk", leave=False):
        my_section = chunks[i]["section"]
        my_source  = chunks[i]["source"]
        candidates = []
        for j in range(n):
            if j == i:
                continue
            if chunks[j]["section"] == my_section:
                continue
            score = float(sim_mat[i, j])
            if score < SIM_THRESHOLD:
                continue
            # prefer cross-book
            cross = chunks[j]["source"] != my_source
            candidates.append((score, cross, j))

        # sort: cross-book first, then by score descending
        candidates.sort(key=lambda x: (-x[1], -x[0]))
        chunks[i]["semantic_links"] = [j for _, _, j in candidates[:TOP_LINKS]]

    return chunks


# ── Layer 3: FAISS index ──────────────────────────────────────────────────────

def build_index(embeddings: np.ndarray):
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    # L2-normalise so inner product = cosine similarity
    norms  = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = (embeddings / np.maximum(norms, 1e-10)).astype(np.float32)
    index.add(normed)
    return index, normed


# ── Retrieval ─────────────────────────────────────────────────────────────────

# ── Fix 1: Skill name enrichment for vague ASSISTments labels ────────────────
# Maps generic skill names to descriptive search phrases the model understands.
SKILL_ENRICHMENT = {
    "Table":
        "reading and interpreting frequency data tables organizing data rows columns",
    "Reading a Ruler or Scale":
        "measuring length using ruler scale inches centimeters millimeters",
    "Pattern Finding":
        "identifying number sequences arithmetic patterns find next term rule",
    "Counting Methods":
        "counting methods fundamental counting principle combinations permutations",
    "Probability of Two Distinct Events":
        "probability of two independent compound events multiplication addition rule P(A and B)",
    "Range":
        "range of a data set maximum value minus minimum value measure of spread",
    "Estimation":
        "estimate approximate answer round numbers front-end estimation",
    "Unit Rate":
        "unit rate ratio per one unit price per item miles per hour simplify rate",
}

# ── Fix 2: Query variants for skills where content exists but single query misses ─
# Each skill gets 2-3 additional focused queries targeting the specific concept.
SKILL_QUERY_VARIANTS: dict[str, list[str]] = {
    "Absolute Value": [
        "absolute value distance from zero on the number line definition",
        "simplify expressions with absolute value bars",
    ],
    "Exponents": [
        "exponent power base notation squared cubed what does exponent mean",
        "simplify expressions with exponents order of operations",
        "evaluate powers of numbers exponent rules",
    ],
    "Rounding": [
        "round decimal to nearest tenth hundredth place value",
        "rounding whole numbers to nearest ten hundred thousand",
        "round numbers using place value rules",
    ],
    "Divisibility Rules": [
        "divisibility rule test if number is divisible by 2 3 5 10",
        "factors divisibility check even odd numbers",
        "determine if a number is divisible rules for divisibility",
    ],
    "Mean": [
        "calculate mean average of a set of numbers sum divided by count",
        "arithmetic mean formula add all values divide by how many",
        "find the average mean of a data set",
    ],
    "Range": [
        "find range of data set subtract minimum from maximum value",
        "range measure of spread in statistics data",
    ],
    "Unit Rate": [
        "unit rate per one ratio simplify to unit rate",
        "find unit rate price per item speed per hour",
        "ratio unit rate proportion equivalent rates",
    ],
    "Estimation": [
        "estimate by rounding to approximate an answer",
        "front-end estimation compatible numbers approximate calculation",
    ],
    "Probability of Two Distinct Events": [
        "probability of two independent events occurring multiplication rule",
        "compound probability P(A and B) P(A or B) addition rule",
        "probability of two events combined",
    ],
    "Table": [
        "frequency table tally organize data into a table",
        "reading a data table rows columns frequency count",
    ],
    "Reading a Ruler or Scale": [
        "measure length with ruler inches feet centimeters scale",
        "reading measurement on a scale ruler inches",
    ],
    "Pattern Finding": [
        "number pattern sequence find the rule arithmetic geometric",
        "identify the pattern next term in a sequence",
    ],
    "Counting Methods": [
        "fundamental counting principle multiply choices combinations",
        "count the number of ways to arrange or choose items",
    ],
    # Moderate matches that can benefit from extra coverage
    "Probability of a Single Event": [
        "probability of a single event fraction favorable outcomes total",
        "basic probability likelihood of one event occurring",
    ],
    "Multiplication and Division Integers": [
        "multiply divide positive negative integers rules sign",
        "rules for multiplying dividing integers negative times negative",
    ],
    "Ordering Integers": [
        "order integers from least to greatest number line negative positive",
        "compare and order negative positive integers",
    ],
    "Percent Discount": [
        "percent discount sale price markdown original price",
        "calculate discount percent off sale price",
    ],
    "Divisibility Rules": [
        "divisibility rules 2 3 4 5 6 9 10 test factor",
        "determine if divisible by checking last digit sum of digits",
    ],
    "Angles on Parallel Lines Cut by a Transversal": [
        "parallel lines transversal corresponding angles alternate interior angles",
        "angle pairs formed by transversal cutting parallel lines",
        "co-interior angles supplementary alternate exterior angles",
    ],
    "Nets of 3D Figures": [
        "net of a three dimensional shape unfolded surface",
        "draw a net for a prism pyramid cube cylinder",
        "surface area net flat pattern 3D figure",
    ],
    "Counting Methods": [
        "fundamental counting principle multiply number of choices",
        "permutations combinations how many ways to arrange choose",
        "counting outcomes tree diagram multiplication rule",
    ],
    "Congruence": [
        "congruent figures same shape same size geometry",
        "congruent triangles SSS SAS ASA AAS",
        "properties of congruent shapes equal sides angles",
    ],
    "Scale Factor": [
        "scale factor ratio of similar figures dimensions",
        "similar figures scale factor proportional sides",
        "how to find scale factor between two similar shapes",
    ],
}


# ── Fix 3: Direct question queries for cross-encoder reranking ───────────────
# The ms-marco cross-encoder was trained on web search Q&A pairs.
# Generic "student needs to revise X" scores very low (-10) for procedural
# textbook chunks. Direct "how to X" questions score much higher (+9).
# These override ONLY the primary query used for cross-encoder scoring —
# the variant queries for bi-encoder retrieval stay unchanged.
SKILL_PRIMARY_QUERY: dict[str, str] = {
    "Mean":
        "how to calculate the mean average of a set of numbers step by step",
    "Absolute Value":
        "what is absolute value and how to simplify absolute value expressions",
    "Exponents":
        "how to evaluate expressions with exponents what does an exponent mean",
    "Divisibility Rules":
        "what are the divisibility rules for 2 3 5 9 10 how to test divisibility",
    "Rounding":
        "how to round whole numbers and decimals to a given place value",
    "Counting Methods":
        "how to count using the fundamental counting principle combinations permutations",
    "Unit Rate":
        "how to find a unit rate from a ratio step by step",
    "Percent Discount":
        "how to calculate percent discount and sale price",
    "Pattern Finding":
        "how to find the rule in a number pattern or sequence",
    "Reading a Ruler or Scale":
        "how to read a ruler and measure length in inches and centimeters",
    "Probability of a Single Event":
        "how to calculate the probability of a single event formula",
    "Multiplication and Division Integers":
        "how to multiply and divide positive and negative integers rules",
    "Ordering Integers":
        "how to order and compare positive and negative integers on a number line",
    "Scale Factor":
        "what is scale factor and how to use it in similar figures",
    "Congruence":
        "what does congruent mean in geometry congruent triangles figures",
    "Nets of 3D Figures":
        "what is a net of a 3D figure how to draw a net",
    "Angles on Parallel Lines Cut by a Transversal":
        "what are the angle relationships when parallel lines are cut by a transversal",
    "Calculations with Similar Figures":
        "how to calculate missing sides and angles in similar figures",
    "Effect of Changing Dimensions of a Shape Prportionally":
        "what happens to area and perimeter when dimensions of a shape change proportionally",
    # Newly covered by Contemporary Mathematics
    "Angles on Parallel Lines Cut by a Transversal":
        "what are the angle pairs formed when parallel lines are cut by a transversal corresponding alternate interior angles",
    "Nets of 3D Figures":
        "what is a net of a three dimensional figure how to draw nets of prisms pyramids",
    "Counting Methods":
        "how to use the fundamental counting principle permutations and combinations to count outcomes",
    "Congruence":
        "what does congruent mean in geometry how to identify congruent figures and triangles",
}


_bi_model  = None
_reranker  = None
_index     = None
_chunks    = None
_normed    = None


def load_artifacts():
    global _bi_model, _reranker, _index, _chunks, _normed
    if _bi_model is None:
        print("  Loading bi-encoder ...")
        _bi_model = SentenceTransformer(EMBED_MODEL)
        print("  Loading cross-encoder ...")
        _reranker = CrossEncoder(RERANK_MODEL)
        _index    = faiss.read_index(INDEX_FILE)
        with open(JSON_FILE, encoding="utf-8") as f:
            _chunks = json.load(f)["chunks"]
        _normed = np.load(EMB_FILE).astype(np.float32)


def retrieve(skill_name: str, top_k: int = 3) -> list[dict]:
    """
    Two-stage retrieval with query expansion and skill enrichment.

    Stage 1 — FAISS bi-encoder across multiple query variants (broad candidate pool)
    Stage 2 — Cross-encoder reranking using the richest query (precise scoring)
    """
    # Apply enrichment if skill name is too vague
    enriched_name = SKILL_ENRICHMENT.get(skill_name, skill_name)

    # Primary query: use direct question if defined, else generic template.
    # The cross-encoder (ms-marco) scores direct "how to X" questions much
    # higher than generic "student needs to revise X" phrasing.
    if skill_name in SKILL_PRIMARY_QUERY:
        primary_query = SKILL_PRIMARY_QUERY[skill_name]
    else:
        primary_query = (
            f"how to understand and solve {enriched_name} "
            f"step by step explanation with examples"
        )

    # All queries to use for candidate retrieval (bi-encoder stage)
    all_queries = [primary_query] + SKILL_QUERY_VARIANTS.get(skill_name, [])

    # ── Stage 1: collect candidates from ALL query variants ──
    seen_ids   = set()
    candidates = []

    for q_text in all_queries:
        q_emb = _bi_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        _, idxs = _index.search(q_emb, BI_CANDIDATES)
        for i in idxs[0]:
            if i < len(_chunks):
                c = _chunks[i]
                if c["chunk_id"] not in seen_ids:
                    candidates.append(c)
                    seen_ids.add(c["chunk_id"])

    # Expand with semantic links from the primary query's top 5 hits
    q_emb = _bi_model.encode([primary_query], normalize_embeddings=True).astype(np.float32)
    _, top_idxs = _index.search(q_emb, 5)
    for i in top_idxs[0]:
        if i < len(_chunks):
            for link_id in _chunks[i].get("semantic_links", []):
                if link_id < len(_chunks) and _chunks[link_id]["chunk_id"] not in seen_ids:
                    candidates.append(_chunks[link_id])
                    seen_ids.add(_chunks[link_id]["chunk_id"])

    if not candidates:
        return []

    # ── Stage 2: cross-encoder rerank using the primary (richest) query ──
    pairs         = [[primary_query, c["text"]] for c in candidates]
    rerank_scores = _reranker.predict(pairs)

    ranked = sorted(zip(rerank_scores, candidates),
                    key=lambda x: x[0], reverse=True)

    results = []
    for score, chunk in ranked[:top_k]:
        results.append({
            "score":          float(score),
            "source":         chunk["source"],
            "chapter":        chunk["chapter"],
            "section":        chunk["section"],
            "section_title":  chunk["section_title"],
            "chunk_type":     chunk["chunk_type"],
            "text":           chunk["text"],
            "semantic_links": chunk.get("semantic_links", []),
        })
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*64}")
    print("  Two-Book Retrieval Pipeline")
    print(f"{'='*64}\n")

    # ── LAYER 1 ──────────────────────────────────────────────────────────────
    print("[Layer 1] Parsing PDFs …")
    all_chunks: list[dict] = []
    book_counts: dict[str, int] = {}

    for source_label, pdf_path in BOOKS.items():
        print(f"  Book: {source_label}  ({os.path.basename(pdf_path)})")
        raw   = parse_book(pdf_path, source_label)
        start = len(all_chunks)
        segs  = build_chunks(raw, start_id=start)
        all_chunks.extend(segs)
        book_counts[source_label] = len(segs)
        print(f"    {len(segs)} chunks")

    pa = book_counts.get("prealgebra", 0)
    st = book_counts.get("statistics",  0)
    print(f"\nLayer 1 complete: {pa} chunks from Prealgebra, "
          f"{st} chunks from Statistics, {pa+st} total\n")

    # ── LAYER 2 ──────────────────────────────────────────────────────────────
    print("[Layer 2] Embedding chunks …")
    bi_model = SentenceTransformer(EMBED_MODEL)
    texts     = [c["text"] for c in all_chunks]
    embeddings = bi_model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    ).astype(np.float32)
    print(f"  Embeddings shape: {embeddings.shape}")

    all_chunks = build_semantic_links(all_chunks, embeddings)
    avg_links  = sum(len(c["semantic_links"]) for c in all_chunks) / max(len(all_chunks), 1)
    print(f"\nLayer 2 complete: semantic links built, avg {avg_links:.2f} links per chunk\n")

    # ── LAYER 3 ──────────────────────────────────────────────────────────────
    print("[Layer 3] Building FAISS index …")
    index, normed = build_index(embeddings)

    faiss.write_index(index, INDEX_FILE)
    np.save(EMB_FILE, normed)

    db = {
        "chunks":              all_chunks,
        "total_chunks":        len(all_chunks),
        "prealgebra_chunks":   book_counts.get("prealgebra", 0),
        "statistics_chunks":   book_counts.get("statistics",  0),
        "model_used":          EMBED_MODEL,
        "created_at":          datetime.now().isoformat(),
    }
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

    print(f"Layer 3 complete: FAISS index saved with {index.ntotal} vectors\n")

    # ── Summary stats ─────────────────────────────────────────────────────────
    type_counts = Counter(c["chunk_type"] for c in all_chunks)
    chap_counts = Counter((c["source"], c["chapter"]) for c in all_chunks)
    avg_wc      = sum(c.get("word_count", wc(c["text"])) for c in all_chunks) / max(len(all_chunks),1)

    print(f"{'='*64}")
    print("  BUILD SUMMARY")
    print(f"{'='*64}")
    print(f"  Total chunks:              {len(all_chunks)}")
    print(f"    Prealgebra:              {book_counts.get('prealgebra',0)}")
    print(f"    Statistics:              {book_counts.get('statistics',0)}")
    print(f"  Average words per chunk:   {avg_wc:.0f}")
    print(f"  Average semantic links:    {avg_links:.2f}")
    print(f"\n  Chunks by type:")
    for t, n in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {t:<20} {n}")

    # ── Retrieval tests ───────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print("  RETRIEVAL TESTS")
    print(f"{'='*64}\n")

    # Populate in-memory caches (avoid re-loading from disk)
    global _bi_model, _reranker, _index, _chunks, _normed
    _bi_model = bi_model
    _index    = index
    _chunks   = all_chunks
    _normed   = normed
    print("  Loading cross-encoder reranker …")
    _reranker = CrossEncoder(RERANK_MODEL)
    print("  Reranker loaded.\n")

    # Load weak skills
    weak_df    = pd.read_csv(WEAK_CSV, encoding="utf-8")
    skill_list = sorted(
        s for s in weak_df["skill_name"].unique()
        if s != "Unknown Skill"
    )

    test_results: dict[str, dict] = {}
    strong, weak_match, no_match  = [], [], []

    for skill in tqdm(skill_list, desc="  Testing skills", unit="skill"):
        results = retrieve(skill, top_k=3)
        if not results:
            test_results[skill] = {"top_result": None, "match_quality": "None"}
            no_match.append(skill)
            continue

        top = results[0]
        quality = "Strong" if top["score"] > 5.0 else "Weak"
        test_results[skill] = {
            "top_result": {
                "source":        top["source"],
                "section":       top["section"],
                "section_title": top["section_title"],
                "chunk_type":    top["chunk_type"],
                "score":         round(top["score"], 4),
                "text":          top["text"][:500],
            },
            "all_results":   [
                {k: v for k, v in r.items() if k != "text"} | {"text": r["text"][:300]}
                for r in results
            ],
            "match_quality": quality,
        }
        if quality == "Strong":
            strong.append(skill)
        else:
            weak_match.append(skill)

        # Print to console
        safe_title   = top["section_title"].encode("ascii","replace").decode()
        safe_preview = top["text"][:300].encode("ascii","replace").decode().replace("\n"," ")
        print(f"Skill: \"{skill}\"")
        print(f"  [{top['score']:+.2f}] {top['source']} | {top['section']} | "
              f"{top['chunk_type']} | {safe_title}")
        print(f"  {safe_preview}...")
        print("-" * 64)

    # Save results
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)
    print(f"\nRetrieval results saved to {RESULTS_FILE}")

    # Final quality summary
    print(f"\n{'='*64}")
    print("  RETRIEVAL QUALITY SUMMARY")
    print(f"{'='*64}")
    print(f"  Strong match (score > 5.0):  {len(strong)}")
    print(f"  Weak match   (score 0–5.0):  {len(weak_match)}")
    print(f"  No match:                    {len(no_match)}")
    if weak_match:
        print(f"\n  Weak matches:")
        for s in weak_match:
            print(f"    - {s}")
    if no_match:
        print(f"\n  No matches:")
        for s in no_match:
            print(f"    - {s}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
