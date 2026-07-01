"""
build_vector_db_v2.py

Replaces the PDF-based pipeline with CNXML source parsing from GitHub.
Fixes the core problem: math formulas are preserved as readable text
via MathML-to-text conversion instead of being silently dropped.

Sources:
  github.com/openstax/osbooks-prealgebra-bundle
  github.com/openstax/osbooks-introductory-statistics-bundle

Pipeline:
  Layer 1 — Download CNXML modules, parse structure, convert MathML to text
  Layer 2 — Embed with Sentence-BERT, build cross-section semantic links
  Layer 3 — L2-normalise, build FAISS IndexFlatIP, save all artifacts
  Retrieval — Bi-encoder (FAISS) + cross-encoder reranking with query expansion
"""

import os, re, json, time, math
import xml.etree.ElementTree as ET
from datetime import datetime
from collections import Counter
from pathlib import Path

import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm import tqdm
import pandas as pd

# ── paths ─────────────────────────────────────────────────────────────────────
BASE         = r"C:\Users\bidog\Desktop\AKT-master"
OUT_DIR      = os.path.join(BASE, "vector_db")
CACHE_DIR    = os.path.join(BASE, "cnxml_cache")
INDEX_FILE   = os.path.join(OUT_DIR, "openstax_chunks.index")
JSON_FILE    = os.path.join(OUT_DIR, "openstax_chunks.json")
EMB_FILE     = os.path.join(OUT_DIR, "embeddings.npy")
RESULTS_FILE = os.path.join(OUT_DIR, "retrieval_test_results.json")
WEAK_CSV     = os.path.join(BASE, "results", "weakness_profiles_named.csv")

os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ── book sources ──────────────────────────────────────────────────────────────
BOOKS = {
    "prealgebra": {
        "collection_url": (
            "https://raw.githubusercontent.com/openstax/osbooks-prealgebra-bundle"
            "/main/collections/prealgebra-2e.collection.xml"
        ),
        "module_url_tpl": (
            "https://raw.githubusercontent.com/openstax/osbooks-prealgebra-bundle"
            "/main/modules/{mid}/index.cnxml"
        ),
    },
    "statistics": {
        "collection_url": (
            "https://raw.githubusercontent.com/openstax/osbooks-introductory-statistics-bundle"
            "/main/collections/introductory-statistics-2e.collection.xml"
        ),
        "module_url_tpl": (
            "https://raw.githubusercontent.com/openstax/osbooks-introductory-statistics-bundle"
            "/main/modules/{mid}/index.cnxml"
        ),
    },
}

# ── config ────────────────────────────────────────────────────────────────────
EMBED_MODEL   = "all-MiniLM-L6-v2"
RERANK_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_WORDS     = 50
MAX_WORDS     = 400
SIM_THRESHOLD = 0.45
TOP_LINKS     = 3
BI_CANDIDATES = 20
REQUEST_DELAY = 0.3   # seconds between GitHub requests (be polite)

# XML namespaces
NS = {
    "c":   "http://cnx.rice.edu/cnxml",
    "m":   "http://www.w3.org/1998/Math/MathML",
    "md":  "http://cnx.rice.edu/mdml",
}
COL_NS = {
    "col": "http://cnx.rice.edu/collxml",
    "md":  "http://cnx.rice.edu/mdml",
}

# ── MathML → readable text ────────────────────────────────────────────────────

def mathml_to_text(el) -> str:
    """
    Recursively convert a MathML element tree to a readable string.
    Handles the most common constructs found in prealgebra / statistics.
    """
    if el is None:
        return ""

    # Strip namespace prefix to get bare tag name
    tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag
    children = list(el)
    text = (el.text or "").strip()

    # Leaf nodes — just return their text
    if tag in ("mn", "mi", "mo", "mtext", "ms"):
        return text

    # Fraction  →  (num / den)
    if tag == "mfrac" and len(children) >= 2:
        num = mathml_to_text(children[0])
        den = mathml_to_text(children[1])
        return f"({num}/{den})"

    # Superscript  →  base^exp
    if tag == "msup" and len(children) >= 2:
        base = mathml_to_text(children[0])
        exp  = mathml_to_text(children[1])
        return f"{base}^{exp}"

    # Subscript  →  base_sub
    if tag == "msub" and len(children) >= 2:
        base = mathml_to_text(children[0])
        sub  = mathml_to_text(children[1])
        return f"{base}_{sub}"

    # Square root  →  sqrt(...)
    if tag == "msqrt":
        inner = " ".join(mathml_to_text(c) for c in children)
        return f"sqrt({inner})"

    # Nth root  →  root[n](...)
    if tag == "mroot" and len(children) >= 2:
        radicand = mathml_to_text(children[0])
        index    = mathml_to_text(children[1])
        return f"root[{index}]({radicand})"

    # Over (e.g. x-bar)  →  over(base, symbol)
    if tag == "mover" and len(children) >= 2:
        base   = mathml_to_text(children[0])
        accent = mathml_to_text(children[1])
        return f"{base}{accent}"

    # Under
    if tag == "munder" and len(children) >= 2:
        base  = mathml_to_text(children[0])
        under = mathml_to_text(children[1])
        return f"{base}_{under}"

    # Everything else (mrow, math, mstyle, etc.) — concatenate children
    parts = []
    if text:
        parts.append(text)
    for child in children:
        parts.append(mathml_to_text(child))
        if child.tail and child.tail.strip():
            parts.append(child.tail.strip())
    return " ".join(p for p in parts if p)


# ── CNXML text extraction ─────────────────────────────────────────────────────

# Tags to skip entirely (exercises, media links, footnotes, metadata)
SKIP_TAGS = {
    "note",          # handled separately by class
    "exercise",      # practice problems
    "figure",        # images
    "table",         # data tables (too noisy)
    "footnote",
    "metadata",
    "glossary",
}

# note classes to skip
SKIP_NOTE_CLASSES = {
    "try", "be-prepared", "media", "checkpoint",
    "link-to-learning", "manipulative-mathematics",
    "your-turn",
}

# note classes to keep as special chunk types
HOWTO_CLASSES    = {"howto"}
EXAMPLE_CLASSES  = {"example"}   # actual <example> tag, not note


def extract_para_text(para_el) -> str:
    """
    Extract clean text from a <para> element, converting inline
    MathML to readable notation and skipping media/image/link tags.
    """
    parts = []

    # Tags whose subtree we skip entirely
    SKIP_INLINE = {"media", "image", "figure", "caption"}
    # Tags that are just inline wrappers — extract their text content
    PASS_THROUGH = {"term", "emphasis", "foreign", "cite", "sup", "sub",
                    "m", "span", "quote", "footnote"}

    def walk(el):
        tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag

        # MathML — convert to readable text
        if tag == "math":
            txt = mathml_to_text(el)
            if txt:
                parts.append(txt)
            if el.tail and el.tail.strip():
                parts.append(el.tail.strip())
            return

        # Skip noisy structural tags
        if tag in SKIP_INLINE:
            if el.tail and el.tail.strip():
                parts.append(el.tail.strip())
            return

        # newline → space (already handled by join, but collect tail)
        if tag == "newline":
            if el.tail and el.tail.strip():
                parts.append(el.tail.strip())
            return

        # link — skip anchor, keep tail text
        if tag == "link":
            if el.tail and el.tail.strip():
                parts.append(el.tail.strip())
            return

        # Collect leading text
        if el.text and el.text.strip():
            parts.append(el.text.strip())

        for child in el:
            walk(child)

        if el.tail and el.tail.strip():
            parts.append(el.tail.strip())

    walk(para_el)
    return " ".join(p for p in parts if p)


def extract_list_text(list_el) -> str:
    """Extract numbered or bulleted list as Step 1. ... Step 2. ... """
    items = list_el.findall("c:item", NS)
    list_type = list_el.get("list-type", "bulleted")
    lines = []
    for idx, item in enumerate(items, 1):
        item_text = " ".join(
            extract_para_text(p)
            for p in item.iter("{http://cnx.rice.edu/cnxml}para")
        )
        if not item_text:
            # item text might be direct text
            item_text = (item.text or "").strip()
        if item_text:
            prefix = f"Step {idx}." if list_type == "enumerated" else "-"
            lines.append(f"{prefix} {item_text}")
    return " ".join(lines)


def extract_note_text(note_el) -> str:
    """Extract text from a <note> element (howto, etc.)"""
    parts = []
    title_el = note_el.find("c:title", NS)
    if title_el is not None and title_el.text:
        parts.append(title_el.text.strip())

    for child in note_el:
        child_tag = child.tag.split("}")[-1]
        if child_tag == "title":
            continue
        elif child_tag == "para":
            t = extract_para_text(child)
            if t:
                parts.append(t)
        elif child_tag == "list":
            t = extract_list_text(child)
            if t:
                parts.append(t)
        elif child_tag == "section":
            t = extract_section_text(child)
            if t:
                parts.append(t)

    return " ".join(parts)


def extract_section_text(section_el) -> str:
    """Recursively extract text from a <section> element."""
    parts = []
    for child in section_el:
        tag = child.tag.split("}")[-1]
        if tag == "title":
            if child.text:
                parts.append(child.text.strip())
        elif tag == "para":
            t = extract_para_text(child)
            if t:
                parts.append(t)
        elif tag == "list":
            t = extract_list_text(child)
            if t:
                parts.append(t)
        elif tag == "note":
            cls = child.get("class", "")
            if cls not in SKIP_NOTE_CLASSES:
                t = extract_note_text(child)
                if t:
                    parts.append(t)
        elif tag == "example":
            # skip nested examples in section text extraction
            pass
        elif tag == "section":
            t = extract_section_text(child)
            if t:
                parts.append(t)
    return " ".join(parts)


def extract_example_text(example_el) -> str:
    """Extract text from an <example> block including problem + solution."""
    parts = []
    for exercise in example_el.findall("c:exercise", NS):
        problem  = exercise.find("c:problem",  NS)
        solution = exercise.find("c:solution", NS)
        if problem is not None:
            for para in problem.iter("{http://cnx.rice.edu/cnxml}para"):
                t = extract_para_text(para)
                if t:
                    parts.append(t)
            for lst in problem.iter("{http://cnx.rice.edu/cnxml}list"):
                t = extract_list_text(lst)
                if t:
                    parts.append(t)
        if solution is not None:
            parts.append("Solution:")
            for para in solution.iter("{http://cnx.rice.edu/cnxml}para"):
                t = extract_para_text(para)
                if t:
                    parts.append(t)
            for lst in solution.iter("{http://cnx.rice.edu/cnxml}list"):
                t = extract_list_text(lst)
                if t:
                    parts.append(t)
    return " ".join(parts)


# ── Downloader + cache ────────────────────────────────────────────────────────

def fetch_url(url: str, cache_path: str) -> str | None:
    """Download URL with caching. Returns content string or None on failure."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return f.read()
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        content = resp.text
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(content)
        time.sleep(REQUEST_DELAY)
        return content
    except Exception as e:
        print(f"    WARNING: failed to fetch {url}: {e}")
        return None


# ── Collection XML parsing ────────────────────────────────────────────────────

def parse_collection(xml_text: str) -> list[dict]:
    """
    Parse a collection XML and return a list of:
      { chapter_num, chapter_title, section_num, module_id }

    Collection XML uses col: prefix (http://cnx.rice.edu/collxml).
    Chapter structure: col:subcollection > md:title + col:content > col:module
    """
    root = ET.fromstring(xml_text)
    entries  = []
    chap_num = 0

    for subcol in root.findall(".//col:subcollection", COL_NS):
        chap_num += 1
        title_el   = subcol.find("md:title", COL_NS)
        chap_title = title_el.text.strip() if (title_el is not None and title_el.text) \
                     else f"Chapter {chap_num}"

        content_el = subcol.find("col:content", COL_NS)
        if content_el is None:
            continue

        sec_num = 0
        for module_el in content_el.findall("col:module", COL_NS):
            mid = module_el.get("document", "")
            if mid:
                entries.append({
                    "chapter_num":   chap_num,
                    "chapter_title": chap_title,
                    "section_num":   sec_num,
                    "module_id":     mid,
                })
                sec_num += 1

    return entries


# ── Layer 1: CNXML → chunks ───────────────────────────────────────────────────

def wc(text: str) -> int:
    return len(text.split())


def split_sentences(text: str, max_words: int) -> list[str]:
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


def make_chunk(cid, source, chap_num, section_str, section_title,
               chunk_type, text) -> dict | None:
    """Apply min/max rules and return a chunk dict or None if too short."""
    text = re.sub(r'\s+', ' ', text).strip()
    if wc(text) < 30:
        return None
    return {
        "chunk_id":      cid,
        "source":        source,
        "chapter":       chap_num,
        "section":       section_str,
        "section_title": section_title,
        "chunk_type":    chunk_type,
        "text":          text,
        "word_count":    wc(text),
        "semantic_links": [],
    }


def parse_module(xml_text: str, source: str, chap_num: int,
                 sec_num: int, start_cid: int) -> list[dict]:
    """
    Parse one CNXML module and return chunks.
    sec_num == 0  →  this is a chapter introduction module
    sec_num >= 1  →  this is section chap_num.sec_num
    """
    section_str   = f"{chap_num}.{sec_num}" if sec_num > 0 else f"{chap_num}.0"
    section_title = ""

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        print(f"    WARNING: XML parse error: {e}")
        return []

    # Get module title — try metadata first, then direct <title> child
    meta = root.find(".//md:title", NS)
    if meta is not None and meta.text:
        section_title = meta.text.strip()
    else:
        direct_title = root.find("c:title", NS)
        if direct_title is not None and direct_title.text:
            section_title = direct_title.text.strip()

    chunks = []
    cid    = start_cid

    # buffer for accumulating section-level body text
    body_parts: list[str] = []

    def flush_body(ctype="section"):
        nonlocal cid
        if body_parts:
            text = " ".join(body_parts)
            c = make_chunk(cid, source, chap_num, section_str,
                           section_title, ctype, text)
            if c:
                chunks.append(c); cid += 1
            body_parts.clear()

    # Walk top-level children of <content>
    content_el = root.find(".//c:content", NS)
    if content_el is None:
        return []

    for child in content_el:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

        # ── HOW TO note ──
        if tag == "note":
            cls = child.get("class", "")
            if cls in SKIP_NOTE_CLASSES:
                continue
            if cls in HOWTO_CLASSES:
                flush_body()
                title_el = child.find("c:title", NS)
                prefix   = ("HOW TO: " + title_el.text.strip()
                             if title_el is not None and title_el.text else "HOW TO")
                text = prefix + " " + extract_note_text(child)
                c = make_chunk(cid, source, chap_num, section_str,
                               section_title, "how_to", text)
                if c:
                    chunks.append(c); cid += 1
            else:
                # other notes (tips, key concepts) → fold into body
                t = extract_note_text(child)
                if t:
                    body_parts.append(t)
            continue

        # ── EXAMPLE block ──
        if tag == "example":
            flush_body()
            text = extract_example_text(child)
            c = make_chunk(cid, source, chap_num, section_str,
                           section_title, "example", text)
            if c:
                chunks.append(c); cid += 1
            continue

        # ── SECTION (subsection) ──
        if tag == "section":
            flush_body()
            sub_title_el = child.find("c:title", NS)
            sub_title    = (sub_title_el.text.strip()
                            if sub_title_el is not None and sub_title_el.text
                            else "")

            # ── Pass 1: always extract how_to and example chunks from ALL
            #    descendants — this runs unconditionally, not gated on body text
            for grandchild in child.iter():
                gc_tag = grandchild.tag.split("}")[-1]
                if gc_tag == "note" and grandchild.get("class", "") in HOWTO_CLASSES:
                    _t = grandchild.find("c:title", NS)
                    _title_txt = (_t.text.strip() if _t is not None and _t.text else "")
                    ht = ("HOW TO: " + _title_txt + " " + extract_note_text(grandchild))
                    c = make_chunk(cid, source, chap_num, section_str,
                                   sub_title or section_title, "how_to", ht)
                    if c:
                        chunks.append(c); cid += 1
                elif gc_tag == "example":
                    et = extract_example_text(grandchild)
                    c = make_chunk(cid, source, chap_num, section_str,
                                   sub_title or section_title, "example", et)
                    if c:
                        chunks.append(c); cid += 1

            # ── Pass 2: build subsection narrative from direct children only
            #    (excludes how_to and example text to avoid duplication)
            narrative = []
            for gc in child:
                gc_tag = gc.tag.split("}")[-1]
                if gc_tag == "title":
                    if gc.text:
                        narrative.append(gc.text.strip())
                elif gc_tag == "para":
                    t = extract_para_text(gc)
                    if t:
                        narrative.append(t)
                elif gc_tag == "list":
                    t = extract_list_text(gc)
                    if t:
                        narrative.append(t)
                elif gc_tag == "note":
                    cls = gc.get("class", "")
                    if cls not in SKIP_NOTE_CLASSES and cls not in HOWTO_CLASSES:
                        t = extract_note_text(gc)
                        if t:
                            narrative.append(t)

            if narrative:
                c = make_chunk(cid, source, chap_num, section_str,
                               sub_title or section_title,
                               "subsection", " ".join(narrative))
                if c:
                    chunks.append(c); cid += 1
            continue

        # ── PARA (body text) ──
        if tag == "para":
            t = extract_para_text(child)
            if t:
                body_parts.append(t)
            continue

        # ── LIST ──
        if tag == "list":
            t = extract_list_text(child)
            if t:
                body_parts.append(t)
            continue

    flush_body()

    # Apply max-word split to oversized chunks
    final = []
    for c in chunks:
        if c["word_count"] > MAX_WORDS:
            parts = split_sentences(c["text"], MAX_WORDS)
            for part in parts:
                pw = wc(part)
                if pw >= 30:
                    nc = dict(c)
                    nc["chunk_id"]   = cid; cid += 1
                    nc["text"]       = part
                    nc["word_count"] = pw
                    nc["semantic_links"] = []
                    final.append(nc)
        else:
            final.append(c)

    # Merge tiny chunks with the next one
    merged = []
    i = 0
    while i < len(final):
        cur = final[i]
        if cur["word_count"] < MIN_WORDS and i + 1 < len(final):
            nxt = final[i + 1]
            merged_text = cur["text"] + " " + nxt["text"]
            nxt["text"]       = merged_text
            nxt["word_count"] = wc(merged_text)
            i += 2
        else:
            merged.append(cur)
            i += 1

    return merged


def parse_book(source: str, book_cfg: dict, start_cid: int) -> list[dict]:
    print(f"\n  [{source}] Fetching collection …")
    coll_cache = os.path.join(CACHE_DIR, f"{source}_collection.xml")
    coll_xml   = fetch_url(book_cfg["collection_url"], coll_cache)
    if not coll_xml:
        print("  ERROR: could not fetch collection XML")
        return []

    entries = parse_collection(coll_xml)
    print(f"  [{source}] {len(entries)} modules across "
          f"{max(e['chapter_num'] for e in entries)} chapters")

    all_chunks = []
    cid        = start_cid

    for entry in tqdm(entries, desc=f"  Parsing {source}", unit="module"):
        mid      = entry["module_id"]
        mod_url  = book_cfg["module_url_tpl"].format(mid=mid)
        mod_cache = os.path.join(CACHE_DIR, f"{source}_{mid}.cnxml")
        xml_text  = fetch_url(mod_url, mod_cache)
        if not xml_text:
            continue

        chunks = parse_module(
            xml_text,
            source       = source,
            chap_num     = entry["chapter_num"],
            sec_num      = entry["section_num"],
            start_cid    = cid,
        )
        all_chunks.extend(chunks)
        if chunks:
            cid = chunks[-1]["chunk_id"] + 1

    return all_chunks


# ── Layer 2: semantic linking ─────────────────────────────────────────────────

def build_semantic_links(chunks: list[dict], embeddings: np.ndarray) -> list[dict]:
    sim_mat = embeddings @ embeddings.T
    for i in tqdm(range(len(chunks)), desc="  Semantic links",
                  unit="chunk", leave=False):
        my_sec = chunks[i]["section"]
        my_src = chunks[i]["source"]
        cands  = []
        for j in range(len(chunks)):
            if j == i or chunks[j]["section"] == my_sec:
                continue
            score = float(sim_mat[i, j])
            if score < SIM_THRESHOLD:
                continue
            cross = chunks[j]["source"] != my_src
            cands.append((score, cross, j))
        cands.sort(key=lambda x: (-x[1], -x[0]))
        chunks[i]["semantic_links"] = [j for _, _, j in cands[:TOP_LINKS]]
    return chunks


# ── Layer 3: FAISS ────────────────────────────────────────────────────────────

def build_index(embeddings: np.ndarray):
    dim    = embeddings.shape[1]
    index  = faiss.IndexFlatIP(dim)
    norms  = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = (embeddings / np.maximum(norms, 1e-10)).astype(np.float32)
    index.add(normed)
    return index, normed


# ── Retrieval ─────────────────────────────────────────────────────────────────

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
    ],
    "Divisibility Rules": [
        "divisibility rule test if number is divisible by 2 3 5 10",
        "factors divisibility check even odd numbers",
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
    ],
    "Estimation": [
        "estimate by rounding to approximate an answer",
        "front-end estimation compatible numbers approximate calculation",
    ],
    "Probability of Two Distinct Events": [
        "probability of two independent events occurring multiplication rule",
        "compound probability P(A and B) P(A or B) addition rule",
    ],
    "Table": [
        "frequency table tally organize data into a table",
        "reading a data table rows columns frequency count",
    ],
    "Reading a Ruler or Scale": [
        "measure length with ruler inches feet centimeters scale",
    ],
    "Pattern Finding": [
        "number pattern sequence find the rule arithmetic geometric",
    ],
    "Counting Methods": [
        "fundamental counting principle multiply choices combinations",
        "count the number of ways to arrange or choose items",
    ],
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
    ],
    "Percent Discount": [
        "percent discount sale price markdown original price",
        "calculate discount percent off sale price",
    ],
}

_bi_model = _reranker = _index = _chunks = _normed = None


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
    enriched_name = SKILL_ENRICHMENT.get(skill_name, skill_name)
    primary_query = (
        f"middle school student needs to revise and understand "
        f"{enriched_name}. Provide a clear explanation with examples "
        f"and step by step method"
    )
    all_queries = [primary_query] + SKILL_QUERY_VARIANTS.get(skill_name, [])

    seen_ids, candidates = set(), []
    for q_text in all_queries:
        q_emb = _bi_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        _, idxs = _index.search(q_emb, BI_CANDIDATES)
        for i in idxs[0]:
            if i < len(_chunks):
                c = _chunks[i]
                if c["chunk_id"] not in seen_ids:
                    candidates.append(c); seen_ids.add(c["chunk_id"])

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

    pairs         = [[primary_query, c["text"]] for c in candidates]
    rerank_scores = _reranker.predict(pairs)
    ranked        = sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)

    return [
        {
            "score":          float(s),
            "source":         c["source"],
            "chapter":        c["chapter"],
            "section":        c["section"],
            "section_title":  c["section_title"],
            "chunk_type":     c["chunk_type"],
            "text":           c["text"],
            "semantic_links": c.get("semantic_links", []),
        }
        for s, c in ranked[:top_k]
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*64}")
    print("  Two-Book CNXML Pipeline  (MathML-aware)")
    print(f"{'='*64}\n")

    # ── Layer 1 ───────────────────────────────────────────────────────────────
    print("[Layer 1] Parsing CNXML source files from GitHub ...\n")
    all_chunks: list[dict] = []
    book_counts: dict[str, int] = {}

    for source, cfg in BOOKS.items():
        chunks = parse_book(source, cfg, start_cid=len(all_chunks))
        all_chunks.extend(chunks)
        book_counts[source] = len(chunks)
        print(f"  {source}: {len(chunks)} chunks")

    pa = book_counts.get("prealgebra", 0)
    st = book_counts.get("statistics",  0)
    print(f"\nLayer 1 complete: {pa} chunks from Prealgebra, "
          f"{st} from Statistics, {pa+st} total\n")

    # ── Layer 2 ───────────────────────────────────────────────────────────────
    print("[Layer 2] Embedding all chunks ...")
    bi_model   = SentenceTransformer(EMBED_MODEL)
    texts      = [c["text"] for c in all_chunks]
    embeddings = bi_model.encode(
        texts, batch_size=64, show_progress_bar=True,
        normalize_embeddings=True
    ).astype(np.float32)
    print(f"  Embeddings: {embeddings.shape}")

    all_chunks = build_semantic_links(all_chunks, embeddings)
    avg_links  = sum(len(c["semantic_links"]) for c in all_chunks) / max(len(all_chunks), 1)
    print(f"\nLayer 2 complete: avg {avg_links:.2f} links/chunk\n")

    # ── Layer 3 ───────────────────────────────────────────────────────────────
    print("[Layer 3] Building FAISS index ...")
    index, normed = build_index(embeddings)
    faiss.write_index(index, INDEX_FILE)
    np.save(EMB_FILE, normed)

    db = {
        "chunks":            all_chunks,
        "total_chunks":      len(all_chunks),
        "prealgebra_chunks": book_counts.get("prealgebra", 0),
        "statistics_chunks": book_counts.get("statistics",  0),
        "model_used":        EMBED_MODEL,
        "created_at":        datetime.now().isoformat(),
    }
    with open(JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    print(f"Layer 3 complete: FAISS index saved with {index.ntotal} vectors\n")

    # ── Summary ───────────────────────────────────────────────────────────────
    type_counts = Counter(c["chunk_type"] for c in all_chunks)
    avg_wc      = sum(c["word_count"] for c in all_chunks) / max(len(all_chunks), 1)

    print(f"{'='*64}")
    print("  BUILD SUMMARY")
    print(f"{'='*64}")
    print(f"  Total chunks:            {len(all_chunks)}")
    print(f"    Prealgebra:            {book_counts.get('prealgebra',0)}")
    print(f"    Statistics:            {book_counts.get('statistics',0)}")
    print(f"  Average words/chunk:     {avg_wc:.0f}")
    print(f"  Average semantic links:  {avg_links:.2f}")
    print(f"\n  Chunks by type:")
    for t, n in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {t:<20} {n}")

    # ── Retrieval tests ────────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print("  RETRIEVAL TESTS")
    print(f"{'='*64}\n")

    global _bi_model, _reranker, _index, _chunks, _normed
    _bi_model = bi_model
    _index    = index
    _chunks   = all_chunks
    _normed   = normed
    print("  Loading cross-encoder ...")
    _reranker = CrossEncoder(RERANK_MODEL)
    print("  Ready.\n")

    weak_df    = pd.read_csv(WEAK_CSV, encoding="utf-8")
    skill_list = sorted(s for s in weak_df["skill_name"].unique()
                        if s != "Unknown Skill")

    test_results: dict = {}
    strong, moderate, poor = [], [], []

    for skill in tqdm(skill_list, desc="  Testing", unit="skill"):
        results = retrieve(skill, top_k=3)
        if not results:
            test_results[skill] = {"top_result": None, "match_quality": "None"}
            poor.append((skill, None)); continue

        top     = results[0]
        score   = top["score"]
        quality = "Strong" if score >= 2.0 else ("Moderate" if score >= -2.0 else "Poor")
        test_results[skill] = {
            "top_result":    {k: v for k, v in top.items() if k != "text"} | {"text": top["text"][:500]},
            "all_results":   [{k: v for k, v in r.items() if k != "text"} | {"text": r["text"][:300]} for r in results],
            "match_quality": quality,
        }
        (strong if quality == "Strong" else moderate if quality == "Moderate" else poor).append((skill, score))

        safe = top["text"][:250].encode("ascii","replace").decode().replace("\n"," ")
        print(f"\n\"{skill}\"")
        print(f"  [{score:+.2f}] {top['source']} | {top['section']} | "
              f"{top['chunk_type']} | {top['section_title'][:40]}")
        print(f"  {safe}...")
        print("-"*64)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*64}")
    print("  FINAL QUALITY SUMMARY")
    print(f"{'='*64}")
    print(f"  Strong   (>= +2.0):  {len(strong):>2}")
    print(f"  Moderate (-2 to 2):  {len(moderate):>2}")
    print(f"  Poor     (< -2.0):   {len(poor):>2}")
    if strong:
        print("\n  Strong matches:")
        for s, sc in sorted(strong, key=lambda x: -x[1]):
            print(f"    [{sc:+.2f}] {s}")
    if poor:
        print("\n  Poor matches:")
        for s, sc in sorted(poor, key=lambda x: (sc is None, sc or 0)):
            sc_str = f"{sc:+.2f}" if sc is not None else "N/A"
            print(f"    [{sc_str}] {s}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
