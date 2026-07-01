"""
Standalone weakness detection script for AKT (Attentive Knowledge Tracing).

Loads the saved AS2009 model, runs inference over all 5 test folds,
and writes per-student per-skill weakness profiles to results/weakness_profiles.csv.
"""
import os
import sys
import json
import math
import numpy as np
import torch
import pandas as pd
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from akt import AKT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PT   = os.path.join(BASE_DIR, "saved_models", "best_model_as2009.pt")
MODEL_CFG  = os.path.join(BASE_DIR, "saved_models", "best_model_as2009_config.json")
DATA_DIR   = os.path.join(BASE_DIR, "data", "assist2009_pid")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "weakness_profiles.csv")

SEQLEN         = 200
N_QUESTION     = 110
SEPARATE_CHAR  = ','
BATCH_SIZE     = 24


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pid_data_with_student_ids(path, n_question, seqlen, sep):
    """
    Mirrors PID_DATA.load_data() from load_data.py but also returns per-sequence
    student IDs so we can attribute predictions back to real students.

    CSV format (4 lines per student):
        line 0: student_id,true_student_id
        line 1: problem_id sequence  (pid)
        line 2: skill/question sequence (q)
        line 3: answer sequence (0/1)
    """
    q_seqs, qa_seqs, p_seqs, sids = [], [], [], []

    with open(path, 'r') as fh:
        lines = [ln.strip() for ln in fh.readlines()]

    i = 0
    while i + 3 < len(lines):
        # skip blank lines
        if not lines[i]:
            i += 1
            continue

        student_id = int(lines[i].split(',')[0])

        P = lines[i + 1].split(sep)
        if P and P[-1] == '':
            P = P[:-1]

        Q = lines[i + 2].split(sep)
        if Q and Q[-1] == '':
            Q = Q[:-1]

        A = lines[i + 3].split(sep)
        if A and A[-1] == '':
            A = A[:-1]

        i += 4

        if len(Q) == 0:
            continue

        # Split long sequences exactly as load_data.py does
        n_split = math.floor(len(Q) / seqlen)
        if len(Q) % seqlen:
            n_split += 1
        n_split = max(n_split, 1)

        for k in range(n_split):
            end_idx = len(Q) if k == n_split - 1 else (k + 1) * seqlen
            q_seq, p_seq, qa_seq = [], [], []
            for j in range(k * seqlen, end_idx):
                if j < len(Q) and Q[j]:
                    q_val  = int(Q[j])
                    a_val  = int(A[j])
                    xa_idx = q_val + a_val * n_question
                    q_seq.append(q_val)
                    p_seq.append(int(P[j]))
                    qa_seq.append(xa_idx)

            q_seqs.append(q_seq)
            p_seqs.append(p_seq)
            qa_seqs.append(qa_seq)
            sids.append(student_id)

    n = len(q_seqs)
    q_arr  = np.zeros((n, seqlen), dtype=np.int64)
    qa_arr = np.zeros((n, seqlen), dtype=np.int64)
    p_arr  = np.zeros((n, seqlen), dtype=np.int64)

    for j in range(n):
        L = len(q_seqs[j])
        q_arr[j, :L]  = q_seqs[j]
        qa_arr[j, :L] = qa_seqs[j]
        p_arr[j, :L]  = p_seqs[j]

    return q_arr, qa_arr, p_arr, np.array(sids, dtype=np.int64)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_akt_model(cfg_path, pt_path):
    with open(cfg_path) as fh:
        cfg = json.load(fh)

    model = AKT(
        n_question=cfg['n_question'],
        n_pid=cfg['n_pid'],
        d_model=cfg['d_model'],
        n_blocks=cfg['n_blocks'],
        kq_same=cfg['kq_same'],
        dropout=cfg['dropout'],
        model_type=cfg['model_type'],
        final_fc_dim=cfg['final_fc_dim'],
        n_heads=cfg['n_heads'],
        d_ff=cfg['d_ff'],
        l2=cfg['l2'],
        separate_qa=cfg['separate_qa'],
    ).to(device)

    checkpoint = torch.load(pt_path, map_location=device)
    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state)
    model.eval()

    print(f"  Model loaded from {pt_path}")
    print(f"  Architecture: n_question={cfg['n_question']}, n_pid={cfg['n_pid']}, "
          f"d_model={cfg['d_model']}, n_blocks={cfg['n_blocks']}")
    print(f"  Reported test AUC: {cfg.get('test_auc', 'N/A')}")
    return model, cfg


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference_batch(model, q_batch, qa_batch, p_batch, n_question):
    """
    Run a single batch through the model and return per-position predictions.

    Returns
    -------
    pred_np   : ndarray (batch_size, seqlen)  sigmoid mastery probabilities
    target_np : ndarray (batch_size, seqlen)  actual responses (0/1), -1 = padding
    """
    # Reproduce the target derivation from run.py exactly:
    #   target = floor((qa - 1) / n_question)
    # When qa == 0 (padding): floor(-1/n_question) = -1  →  masked out
    # When qa > 0: floor((qa-1)/n_question) ∈ {0, 1}     →  actual answer
    target_np = np.floor((qa_batch - 1) / n_question).astype(np.float32)

    q_t      = torch.from_numpy(q_batch).long().to(device)
    qa_t     = torch.from_numpy(qa_batch).long().to(device)
    target_t = torch.from_numpy(target_np).float().to(device)
    p_t      = torch.from_numpy(p_batch).long().to(device)

    with torch.no_grad():
        _loss, pred, _ct = model(q_t, qa_t, target_t, p_t)

    # pred is (batch_size * seqlen,) flattened after sigmoid
    pred_np = pred.cpu().numpy().reshape(q_batch.shape[0], q_batch.shape[1])
    return pred_np, target_np


# ---------------------------------------------------------------------------
# Weakness computation
# ---------------------------------------------------------------------------

def compute_weakness_profiles(seq_sids, seq_q, seq_preds, seq_targets):
    """
    Aggregate per-(student, skill) attempt histories and apply the three
    weakness conditions.

    At each valid (non-padded) timestep t:
        pred[t]   = mastery probability for skill q[t]   (Signal 1 component)
        target[t] = actual response (0 or 1)             (Signal 3 not used directly)

    Conditions for WEAK flag:
        Signal 1: avg_mastery_prob < 0.5
        Signal 2: attempt_count >= 3
        Signal 3: not_recovering == True
                  (recent_avg <= early_avg + 0.1, or <= 3 total attempts)
    """
    # student_id -> skill_id -> list of mastery probs (in order of occurrence)
    skill_probs = defaultdict(lambda: defaultdict(list))

    for sid, q_seq, pred_seq, tgt_seq in zip(seq_sids, seq_q, seq_preds, seq_targets):
        for t in range(len(q_seq)):
            skill = int(q_seq[t])
            if skill == 0:                      # padding
                continue
            if tgt_seq[t] < -0.9:              # padded target → skip
                continue
            skill_probs[int(sid)][skill].append(float(pred_seq[t]))

    rows = []
    for student_id in sorted(skill_probs.keys()):
        for skill_id, probs in skill_probs[student_id].items():
            attempt_count    = len(probs)
            avg_mastery_prob = float(np.mean(probs))

            if attempt_count > 3:
                recent_avg   = float(np.mean(probs[-3:]))
                early_avg    = float(np.mean(probs[:-3]))
                not_recovering = recent_avg <= early_avg + 0.1
            else:
                # Fewer than / equal to 3 attempts: treat as not recovering
                recent_avg     = float(np.mean(probs))
                early_avg      = 0.0
                not_recovering = True

            is_weak = (
                avg_mastery_prob < 0.5
                and attempt_count >= 3
                and not_recovering
            )

            rows.append({
                'student_id':        student_id,
                'skill_id':          skill_id,
                'avg_mastery_prob':  round(avg_mastery_prob, 4),
                'attempt_count':     attempt_count,
                'recent_avg_mastery': round(recent_avg, 4),
                'early_avg_mastery': round(early_avg, 4),
                'is_weak':           is_weak,
            })

    df = pd.DataFrame(rows, columns=[
        'student_id', 'skill_id', 'avg_mastery_prob', 'attempt_count',
        'recent_avg_mastery', 'early_avg_mastery', 'is_weak'
    ])
    df = df.sort_values(['student_id', 'avg_mastery_prob'],
                        ascending=[True, True]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Load model ---
    print("\n[1/4] Loading model...")
    model, cfg = load_akt_model(MODEL_CFG, MODEL_PT)
    n_question = cfg['n_question']

    # --- Load test data ---
    print("\n[2/4] Loading test data...")
    q_parts, qa_parts, p_parts, sid_parts = [], [], [], []
    for fold in range(1, 6):
        path = os.path.join(DATA_DIR, f"assist2009_pid_test{fold}.csv")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found — skipping fold {fold}")
            continue
        q_arr, qa_arr, p_arr, sids = load_pid_data_with_student_ids(
            path, n_question, SEQLEN, SEPARATE_CHAR
        )
        q_parts.append(q_arr);  qa_parts.append(qa_arr)
        p_parts.append(p_arr);  sid_parts.append(sids)
        print(f"  Fold {fold}: {len(sids)} sequences, "
              f"{np.unique(sids).size} unique students")

    q_all   = np.concatenate(q_parts,   axis=0)
    qa_all  = np.concatenate(qa_parts,  axis=0)
    p_all   = np.concatenate(p_parts,   axis=0)
    sid_all = np.concatenate(sid_parts, axis=0)
    n_total = len(q_all)
    print(f"  Combined: {n_total} sequences, {np.unique(sid_all).size} unique students")

    # --- Run inference ---
    print("\n[3/4] Running inference...")
    N_batches = math.ceil(n_total / BATCH_SIZE)

    all_sids, all_q, all_preds, all_targets = [], [], [], []
    students_seen = set()

    for b in range(N_batches):
        start = b * BATCH_SIZE
        end   = min(start + BATCH_SIZE, n_total)

        pred_batch, tgt_batch = run_inference_batch(
            model,
            q_all[start:end],
            qa_all[start:end],
            p_all[start:end],
            n_question,
        )

        for i in range(end - start):
            sid = int(sid_all[start + i])
            all_sids.append(sid)
            all_q.append(q_all[start + i])
            all_preds.append(pred_batch[i])
            all_targets.append(tgt_batch[i])
            students_seen.add(sid)

        # Progress: roughly every 100 unique new students or on last batch
        if len(students_seen) % 100 == 0 or end == n_total:
            print(f"  {end}/{n_total} sequences | "
                  f"{len(students_seen)} unique students processed")

    print(f"  Inference complete.")

    # --- Compute weakness profiles ---
    print("\n[4/4] Computing weakness profiles...")
    df = compute_weakness_profiles(all_sids, all_q, all_preds, all_targets)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved to {OUTPUT_CSV}")

    # --- Summary ---
    total_students = df['student_id'].nunique()
    total_pairs    = len(df)
    total_weak     = int(df['is_weak'].sum())
    avg_weak       = df.groupby('student_id')['is_weak'].sum().mean()

    top5 = (
        df[df['is_weak']]
        .groupby('skill_id').size()
        .sort_values(ascending=False)
        .head(5)
    )

    print("\n" + "=" * 52)
    print("  WEAKNESS PROFILE SUMMARY")
    print("=" * 52)
    print(f"  Total students processed:       {total_students}")
    print(f"  Total (student, skill) pairs:   {total_pairs}")
    print(f"  Total weak skill instances:     {total_weak}")
    print(f"  Avg weak skills per student:    {avg_weak:.2f}")
    print()
    print("  Top 5 most commonly weak skills:")
    for skill_id, count in top5.items():
        print(f"    Skill {skill_id:>4d}:  {count} students")
    print("=" * 52)
    print()


if __name__ == "__main__":
    main()
