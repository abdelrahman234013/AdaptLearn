#!/usr/bin/env python3
"""
finetune_flan_t5.py
Fine-tunes FLAN-T5-Large for topic-controlled math question generation.
Following T-CQG paper (Li et al., LAK 2025) — MixOpenStax2X dataset.

─── RunPod setup ───────────────────────────────────────────────
pip install transformers datasets torch evaluate sacrebleu rouge-score tqdm accelerate sentencepiece

Upload to /workspace/flan_t5_math_qg/:
    train.json   val.json   test.json

Then run:
    python finetune_flan_t5.py
────────────────────────────────────────────────────────────────
"""

import json
import os
import random
import shutil
import time
import zipfile
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm
from sacrebleu.metrics import BLEU as SacreBLEU
from rouge_score import rouge_scorer as rs

# ── Memory allocator — reduces fragmentation on single-GPU training ──────────
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ── Reproducibility ──────────────────────────────────────────
torch.manual_seed(42)
torch.cuda.manual_seed(42)
random.seed(42)

# ── Paths ────────────────────────────────────────────────────
WORK_DIR    = Path("/workspace/flan_t5_math_qg")
TRAIN_PATH  = WORK_DIR / "train.json"
VAL_PATH    = WORK_DIR / "val.json"
TEST_PATH   = WORK_DIR / "test.json"
BEST_DIR    = WORK_DIR / "best_model"
BASE_SCORES = WORK_DIR / "base_model_scores.json"
FT_SCORES   = WORK_DIR / "finetuned_model_scores.json"
HIST_PATH   = WORK_DIR / "training_history.json"
REPORT_PATH = WORK_DIR / "comparison_report.txt"
WORK_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ───────────────────────────────────────────────────
MODEL_NAME     = "google/flan-t5-large"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_INPUT_LEN  = 512
MAX_OUTPUT_LEN = 256
EPOCHS         = 5
LR             = 1e-4
WEIGHT_DECAY   = 0.01
WARMUP_STEPS   = 100
PATIENCE       = 3

GEN_KWARGS = dict(
    max_new_tokens      = MAX_OUTPUT_LEN,
    num_beams           = 4,
    early_stopping      = True,
    no_repeat_ngram_size= 3,
)

# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────

class MathQGDataset(Dataset):
    """Torch Dataset for seq2seq math question generation."""

    def __init__(self, data: list, tokenizer: T5Tokenizer) -> None:
        self.data      = data
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]

        inp = self.tokenizer(
            item["input"],
            max_length=MAX_INPUT_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        out = self.tokenizer(
            item["output"],
            max_length=MAX_OUTPUT_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = out.input_ids.squeeze().clone()
        # Replace padding token id with -100 so it's ignored in the loss
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      inp.input_ids.squeeze(),
            "attention_mask": inp.attention_mask.squeeze(),
            "labels":         labels,
        }

# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def compute_bleu(hypotheses: list, references: list) -> dict:
    """Compute BLEU-1 … BLEU-4 using sacrebleu corpus scoring."""
    if not hypotheses:
        return {f"bleu_{n}": 0.0 for n in range(1, 5)}
    scores = {}
    for n in range(1, 5):
        result = SacreBLEU(max_ngram_order=n).corpus_score(hypotheses, [references])
        scores[f"bleu_{n}"] = round(result.score / 100, 4)
    return scores


def compute_rouge(hypotheses: list, references: list) -> dict:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L (micro-average F1)."""
    if not hypotheses:
        return {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}
    scorer = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1 = r2 = rl = 0.0
    for hyp, ref in zip(hypotheses, references):
        s   = scorer.score(ref, hyp)
        r1 += s["rouge1"].fmeasure
        r2 += s["rouge2"].fmeasure
        rl += s["rougeL"].fmeasure
    n = len(hypotheses)
    return {
        "rouge_1": round(r1 / n, 4),
        "rouge_2": round(r2 / n, 4),
        "rouge_l": round(rl / n, 4),
    }


def compute_all(hyps: list, refs: list) -> dict:
    return {**compute_bleu(hyps, refs), **compute_rouge(hyps, refs)}

# ─────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────

def batch_generate(
    model:      T5ForConditionalGeneration,
    tokenizer:  T5Tokenizer,
    texts:      list,
    batch_size: int  = 8,
    desc:       str  = "Generating",
) -> list:
    """
    Run batched inference on a list of input strings.
    Returns decoded outputs in the same order as inputs.
    """
    model.eval()
    results = []

    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=True):
        chunk = texts[i : i + batch_size]
        enc   = tokenizer(
            chunk,
            max_length=MAX_INPUT_LEN,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.no_grad():
            out = model.generate(
                enc.input_ids,
                attention_mask=enc.attention_mask,
                **GEN_KWARGS,
            )

        results.extend(tokenizer.batch_decode(out, skip_special_tokens=True))

    return results


def evaluate_dataset(
    model:     T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    data:      list,
    label:     str = "Model",
) -> tuple:
    """
    Full evaluation on a dataset list.
    Returns (scores_dict, generated_list).
    generated_list is in the same order as data — needed for the side-by-side report.
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating  : {label}")
    print(f"  Examples    : {len(data)}")
    print("=" * 60)

    texts      = [ex["input"]  for ex in data]
    references = [ex["output"] for ex in data]
    generated  = batch_generate(model, tokenizer, texts, batch_size=8, desc=f"  [{label}]")

    # Overall metrics
    overall = compute_all(generated, references)

    # Split by question type
    mcq_pairs = [
        (generated[i], references[i])
        for i, ex in enumerate(data)
        if ex.get("question_type") == "mcq"
    ]
    oe_pairs = [
        (generated[i], references[i])
        for i, ex in enumerate(data)
        if ex.get("question_type") == "open_ended"
    ]

    mcq_g, mcq_r = (zip(*mcq_pairs) if mcq_pairs else ([], []))
    oe_g,  oe_r  = (zip(*oe_pairs)  if oe_pairs  else ([], []))

    mcq_scores = compute_all(list(mcq_g), list(mcq_r)) if mcq_g else {}
    oe_scores  = compute_all(list(oe_g),  list(oe_r))  if oe_g  else {}

    # 10 random samples for the JSON file
    sample_idxs = random.sample(range(len(data)), min(10, len(data)))
    samples = [
        {
            "skill":         data[i].get("skill", ""),
            "question_type": data[i].get("question_type", ""),
            "input":         data[i]["input"],
            "reference":     references[i],
            "generated":     generated[i],
        }
        for i in sample_idxs
    ]

    scores = {
        "overall":            overall,
        "mcq_only":           mcq_scores,
        "open_ended_only":    oe_scores,
        "sample_generations": samples,
    }

    # Console summary
    print(f"\n  {label} — Overall:")
    for k, v in overall.items():
        print(f"    {k:<12}: {v:.4f}")
    print(f"  MCQ examples       : {len(mcq_pairs)}")
    print(f"  Open-ended examples: {len(oe_pairs)}")

    return scores, generated

# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def run_train_epoch(
    model:      T5ForConditionalGeneration,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    scheduler,
    scaler:     GradScaler,
    grad_accum: int,
) -> float:
    """One training epoch. Returns average loss per batch."""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="  train", leave=False)):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        with autocast(dtype=torch.bfloat16):
            loss = model(**batch).loss / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        # Undo the /grad_accum so logged loss matches true batch loss
        total_loss += loss.item() * grad_accum

    return total_loss / len(loader)


def run_val_loss(
    model:  T5ForConditionalGeneration,
    loader: DataLoader,
) -> float:
    """Compute average validation loss. No gradient computation."""
    model.eval()
    total = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="  val loss", leave=False):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with autocast(dtype=torch.bfloat16):
                total += model(**batch).loss.item()

    return total / len(loader)


def finetune(
    model:      T5ForConditionalGeneration,
    tokenizer:  T5Tokenizer,
    train_data: list,
    val_data:   list,
    batch_size: int,
    grad_accum: int,
) -> tuple:
    """
    Full training loop with early stopping.
    Returns (best_val_loss, epoch_history, best_epoch, total_minutes).
    """
    train_ds = MathQGDataset(train_data, tokenizer)
    val_ds   = MathQGDataset(val_data,   tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    eff_batch   = batch_size * grad_accum
    total_steps = (len(train_loader) // grad_accum) * EPOCHS

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps)
    scaler    = GradScaler()

    print(f"\n{'='*60}")
    print(f"  Fine-tuning FLAN-T5-Large")
    print(f"  batch={batch_size}  grad_accum={grad_accum}  "
          f"effective_batch={eff_batch}")
    print(f"  epochs={EPOCHS}  lr={LR}  weight_decay={WEIGHT_DECAY}")
    print(f"  warmup={WARMUP_STEPS}  total_opt_steps={total_steps}")
    print(f"  train={len(train_data)}  val={len(val_data)}")
    print("=" * 60)

    # Gradient checkpointing trades compute for memory:
    # recomputes activations during backward instead of storing them all.
    # Cuts ~6-8 GB of activation memory for FLAN-T5-Large at seq_len=512.
    model.gradient_checkpointing_enable()
    model.config.use_cache = False   # required when gradient checkpointing is on
    print("  Gradient checkpointing: ON  (use_cache disabled during training)")

    best_val_loss = float("inf")
    patience_cnt  = 0
    best_epoch    = 1
    history       = []
    t0            = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()

        # ── Train ───────────────────────────────────────────
        train_loss = run_train_epoch(
            model, train_loader, optimizer, scheduler, scaler, grad_accum
        )

        # ── Validation loss ─────────────────────────────────
        val_loss = run_val_loss(model, val_loader)

        # ── BLEU-4 + ROUGE-L on 50 random val examples ─────
        sample_val = random.sample(val_data, min(50, len(val_data)))
        val_gen    = batch_generate(
            model, tokenizer,
            [ex["input"] for ex in sample_val],
            batch_size=8,
            desc="  val sample",
        )
        val_ref = [ex["output"] for ex in sample_val]
        bleu4  = compute_bleu(val_gen,  val_ref)["bleu_4"]
        rougeL = compute_rouge(val_gen, val_ref)["rouge_l"]

        ep_mins   = (time.time() - ep_start) / 60
        eta_mins  = ep_mins * (EPOCHS - epoch)

        print(
            f"  Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"BLEU-4: {bleu4:.4f} | "
            f"ROUGE-L: {rougeL:.4f} | "
            f"Time: {ep_mins:.1f}m | "
            f"ETA: {eta_mins:.1f}m"
        )

        history.append({
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "val_loss":   round(val_loss,   4),
            "bleu_4":     round(bleu4,      4),
            "rouge_l":    round(rougeL,     4),
        })

        # ── Save best / early stop ──────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            patience_cnt  = 0
            BEST_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(BEST_DIR))
            tokenizer.save_pretrained(str(BEST_DIR))
            print(f"  ✓ Best model saved  (val_loss={val_loss:.4f})")
        else:
            patience_cnt += 1
            print(f"  No improvement — patience {patience_cnt}/{PATIENCE}")
            if patience_cnt >= PATIENCE:
                print(f"  Early stopping triggered at epoch {epoch}.")
                break

    total_mins = (time.time() - t0) / 60
    return best_val_loss, history, best_epoch, total_mins

# ─────────────────────────────────────────────────────────────
# COMPARISON REPORT
# ─────────────────────────────────────────────────────────────

def build_report(
    base_scores: dict,
    ft_scores:   dict,
    history:     dict,
    base_gens:   list,
    ft_gens:     list,
    test_data:   list,
    n_train:     int,
    n_val:       int,
) -> str:
    METRIC_KEYS = ["bleu_1", "bleu_2", "bleu_3", "bleu_4",
                   "rouge_1", "rouge_2", "rouge_l"]
    SEP  = "=" * 56
    SEP2 = "-" * 56

    def label(k: str) -> str:
        return k.upper().replace("_", "-")

    def table(base_d: dict, ft_d: dict) -> str:
        hdr  = f"{'Metric':<14}{'Base Model':>12}{'Fine-tuned':>14}{'Improvement':>16}"
        rows = [hdr, "-" * len(hdr)]
        for k in METRIC_KEYS:
            if k in base_d and k in ft_d:
                b, f   = base_d[k], ft_d[k]
                delta  = f - b
                sign   = "+" if delta >= 0 else ""
                rows.append(
                    f"{label(k):<14}{b:>12.4f}{f:>14.4f}"
                    f"{sign + f'{delta:.4f}':>16}"
                )
        return "\n".join(rows)

    lines = [
        SEP,
        "FLAN-T5-Large: Base vs Fine-tuned Comparison",
        "Following T-CQG (Li et al., LAK 2025) evaluation protocol",
        SEP, "",
        "OVERALL RESULTS:",
        table(base_scores["overall"], ft_scores["overall"]),
        "",
        "MCQ QUESTIONS ONLY:",
    ]
    lines.append(
        table(base_scores.get("mcq_only", {}), ft_scores.get("mcq_only", {}))
        if base_scores.get("mcq_only")
        else "(no MCQ examples in test set)"
    )
    lines += ["", "OPEN-ENDED QUESTIONS ONLY:"]
    lines.append(
        table(base_scores.get("open_ended_only", {}), ft_scores.get("open_ended_only", {}))
        if base_scores.get("open_ended_only")
        else "(no open-ended examples in test set)"
    )

    lines += ["", "SAMPLE GENERATIONS (5 MCQ + 5 open-ended):", SEP2]

    mcq_shown = oe_shown = 0
    for i, ex in enumerate(test_data):
        qtype = ex.get("question_type", "")
        want  = (qtype == "mcq" and mcq_shown < 5) or \
                (qtype == "open_ended" and oe_shown < 5)
        if want:
            if qtype == "mcq":        mcq_shown += 1
            if qtype == "open_ended": oe_shown  += 1
            lines += [
                f"Skill      : {ex.get('skill', '?')}",
                f"Type       : {qtype}",
                f"Input      : {ex['input'][:100]}...",
                f"Reference  : {ex['output'][:200]}",
                f"Base model : {base_gens[i][:200]}",
                f"Fine-tuned : {ft_gens[i][:200]}",
                SEP2,
            ]
        if mcq_shown >= 5 and oe_shown >= 5:
            break

    # Training summary
    ep_hist  = history.get("epochs", [])
    best_ep  = history.get("best_epoch", "?")
    tot_mins = history.get("total_training_time_minutes", 0)

    lines += [
        "",
        SEP,
        "Training Summary:",
        f"  Dataset         : {n_train} train / {n_val} val / {len(test_data)} test",
        f"  Best epoch      : {best_ep}",
        f"  Training time   : {tot_mins} minutes",
        f"  Model size      : ~3 GB",
        "",
        "Epoch-by-epoch history:",
        f"  {'Epoch':>5}  {'Train Loss':>10}  {'Val Loss':>9}  "
        f"{'BLEU-4':>7}  {'ROUGE-L':>8}",
        "  " + "-" * 48,
    ]
    for ep in ep_hist:
        lines.append(
            f"  {ep['epoch']:>5}  {ep['train_loss']:>10.4f}  "
            f"{ep['val_loss']:>9.4f}  {ep['bleu_4']:>7.4f}  "
            f"{ep['rouge_l']:>8.4f}"
        )
    lines.append(SEP)
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "=" * 60)
    print("  FLAN-T5-Large  ·  Topic-Controlled Math QG")
    print("  T-CQG paper (Li et al., LAK 2025)")
    print("=" * 60)

    # ── GPU info ─────────────────────────────────────────────
    if not torch.cuda.is_available():
        print("\nWARNING: CUDA not available. Training will be very slow.")
    else:
        props = torch.cuda.get_device_properties(0)
        print(f"\nGPU  : {props.name}")
        print(f"VRAM : {props.total_memory / 1e9:.1f} GB")
        print(torch.cuda.memory_summary(device=0, abbreviated=True))

    # ── Verify input files ───────────────────────────────────
    for p in (TRAIN_PATH, VAL_PATH, TEST_PATH):
        if not p.exists():
            raise FileNotFoundError(
                f"\nMissing: {p}\n"
                f"Please upload train.json, val.json, test.json to {WORK_DIR}"
            )

    # ── Load data ────────────────────────────────────────────
    print("\nLoading data...")
    with open(TRAIN_PATH) as f: train_data = json.load(f)
    with open(VAL_PATH)   as f: val_data   = json.load(f)
    with open(TEST_PATH)  as f: test_data  = json.load(f)
    print(f"  train={len(train_data)}  val={len(val_data)}  test={len(test_data)}")

    print(f"\nLoading tokenizer ({MODEL_NAME})...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

    # ─────────────────────────────────────────────────────────
    # STEP 1 — Evaluate BASE model (no fine-tuning)
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 1 — Base Model Evaluation (no fine-tuning)")
    print("─" * 60)

    base_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    base_scores, base_gens = evaluate_dataset(
        base_model, tokenizer, test_data, "Base FLAN-T5-Large"
    )

    with open(BASE_SCORES, "w") as f:
        json.dump(base_scores, f, indent=2)
    print(f"\n  Saved → {BASE_SCORES}")

    # Free GPU before training
    del base_model
    torch.cuda.empty_cache()
    print("  Base model unloaded — GPU memory freed.")

    # ─────────────────────────────────────────────────────────
    # STEP 2 — Fine-tune
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 2 — Fine-tune FLAN-T5-Large")
    print("─" * 60)

    BATCH_SIZE = 8
    GRAD_ACCUM = 2

    ft_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)

    try:
        best_val_loss, ep_hist, best_epoch, total_mins = finetune(
            ft_model, tokenizer, train_data, val_data, BATCH_SIZE, GRAD_ACCUM
        )

    except torch.cuda.OutOfMemoryError:
        import gc
        print(
            "\n⚠  GPU OUT OF MEMORY with batch=8. "
            "Retrying with batch_size=4, grad_accum=4 (effective batch stays 16)..."
        )
        del ft_model
        # gc.collect() releases Python's exception traceback, which otherwise
        # holds live references to the crashed model's optimizer and tensors,
        # preventing torch.cuda.empty_cache() from actually freeing GPU memory.
        gc.collect()
        torch.cuda.empty_cache()
        BATCH_SIZE = 4
        GRAD_ACCUM = 4
        ft_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
        best_val_loss, ep_hist, best_epoch, total_mins = finetune(
            ft_model, tokenizer, train_data, val_data, BATCH_SIZE, GRAD_ACCUM
        )

    history = {
        "epochs":                      ep_hist,
        "best_epoch":                  best_epoch,
        "best_val_loss":               round(best_val_loss, 4),
        "total_training_time_minutes": round(total_mins, 1),
    }
    with open(HIST_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  Training history → {HIST_PATH}")

    del ft_model
    torch.cuda.empty_cache()
    print("  Fine-tuned model unloaded — GPU memory freed.")

    # ─────────────────────────────────────────────────────────
    # STEP 3 — Evaluate FINE-TUNED model
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 3 — Fine-tuned Model Evaluation")
    print("─" * 60)

    ft_model = T5ForConditionalGeneration.from_pretrained(str(BEST_DIR)).to(DEVICE)
    ft_scores, ft_gens = evaluate_dataset(
        ft_model, tokenizer, test_data, "Fine-tuned FLAN-T5-Large"
    )

    with open(FT_SCORES, "w") as f:
        json.dump(ft_scores, f, indent=2)
    print(f"\n  Saved → {FT_SCORES}")

    # ─────────────────────────────────────────────────────────
    # STEP 4 — Comparison report
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 4 — Comparison Report")
    print("─" * 60)

    report = build_report(
        base_scores, ft_scores, history,
        base_gens, ft_gens, test_data,
        n_train=len(train_data), n_val=len(val_data),
    )
    print("\n" + report)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"\n  Saved → {REPORT_PATH}")

    # ─────────────────────────────────────────────────────────
    # STEP 5 — Compress for download
    # ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 5 — Compressing Files for Download")
    print("─" * 60)

    # Best model → zip
    model_zip = str(WORK_DIR / "flan_t5_math_qg_best")
    shutil.make_archive(model_zip, "zip", str(BEST_DIR))
    print(f"  Model zip   → {model_zip}.zip")

    # All results → zip
    results_zip = WORK_DIR / "all_results.zip"
    with zipfile.ZipFile(results_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in (BASE_SCORES, FT_SCORES, HIST_PATH, REPORT_PATH):
            if p.exists():
                zf.write(p, p.name)
    print(f"  Results zip → {results_zip}")

    print("\n" + "=" * 60)
    print("All done! Download these files from RunPod:")
    print("  1. flan_t5_math_qg_best.zip   (your trained model, ~3 GB)")
    print("  2. all_results.zip            (scores, history, report)")
    print("=" * 60)


if __name__ == "__main__":
    main()
