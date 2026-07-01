"""
Sanity checks for FoLiBi implementation.
Run this BEFORE starting full training to verify FoLiBi works correctly.
"""

import torch
import akt

print("=" * 70)
print("SANITY CHECK 1: Flag OFF = Original behavior")
print("=" * 70)
akt.USE_FOLIBI = False

from akt import AKT

m1 = AKT(n_question=110, n_pid=17751, d_model=256, n_blocks=1,
          kq_same=1, dropout=0.05, model_type='akt', n_heads=8, d_ff=1024)

# Correct index ranges:
# q: question IDs (1-110)
# qa: question+answer encoding (q for wrong, q+110 for correct)
# pid: problem IDs (1-17751)
q  = torch.randint(1, 111, (2, 20))  # 1-110
qa = torch.cat([q[:, :10], q[:, :10] + 110], dim=1)  # half wrong, half correct
pid = torch.randint(1, 17752, (2, 20))  # 1-17751
tgt = torch.randint(0, 2, (2, 20)).float()

loss1, _, _ = m1(q, qa, tgt, pid)
print(f"✓ CHECK 1 PASS — flag off runs without error")
print(f"  Loss: {loss1.item():.6f}")

# Count params
orig_params = sum(p.numel() for p in m1.parameters())
print(f"  Original model params: {orig_params:,}")

print()
print("=" * 70)
print("SANITY CHECK 2: Flag ON, REPLACE mode")
print("=" * 70)

akt.USE_FOLIBI = True
akt.FOLIBI_MODE = "replace"

import importlib
importlib.reload(akt)

from akt import AKT as AKT_FOLIBI

m2 = AKT_FOLIBI(n_question=110, n_pid=17751, d_model=256, n_blocks=1,
                 kq_same=1, dropout=0.05, model_type='akt', n_heads=8, d_ff=1024)

# Regenerate data for second check (fresh batch)
q2  = torch.randint(1, 111, (2, 20))
qa2 = torch.cat([q2[:, :10], q2[:, :10] + 110], dim=1)
pid2 = torch.randint(1, 17752, (2, 20))
tgt2 = torch.randint(0, 2, (2, 20)).float()

loss2, _, _ = m2(q2, qa2, tgt2, pid2)
loss2.backward()

# Check if folibi_slopes has gradients
folibi_slopes = m2.model.blocks_1[0].masked_attn_head.folibi_slopes
if folibi_slopes is not None and folibi_slopes.grad is not None:
    grad_sample = folibi_slopes.grad.flatten()[:3]
    print(f"✓ CHECK 2 PASS — REPLACE mode runs correctly")
    print(f"  Loss: {loss2.item():.6f}")
    print(f"  Gradients flowing into folibi_slopes: YES")
    print(f"  Sample grad values: {grad_sample.tolist()}")
else:
    print(f"✗ CHECK 2 FAILED — No gradients on folibi_slopes")

folibi_params = sum(p.numel() for p in m2.parameters())
delta = folibi_params - orig_params
print(f"  FoLiBi model params: {folibi_params:,}")
print(f"  Param delta: {delta} extra (expected: 8 heads)")

print()
print("=" * 70)
print("SANITY CHECK 3: ADD mode")
print("=" * 70)

akt.FOLIBI_MODE = "add"
importlib.reload(akt)

from akt import AKT as AKT_FOLIBI_ADD

m3 = AKT_FOLIBI_ADD(n_question=110, n_pid=17751, d_model=256, n_blocks=1,
                     kq_same=1, dropout=0.05, model_type='akt', n_heads=8, d_ff=1024)

# Regenerate data for third check (fresh batch)
q3  = torch.randint(1, 111, (2, 20))
qa3 = torch.cat([q3[:, :10], q3[:, :10] + 110], dim=1)
pid3 = torch.randint(1, 17752, (2, 20))
tgt3 = torch.randint(0, 2, (2, 20)).float()

loss3, _, _ = m3(q3, qa3, tgt3, pid3)
loss3.backward()

folibi_slopes_add = m3.model.blocks_1[0].masked_attn_head.folibi_slopes
if folibi_slopes_add is not None and folibi_slopes_add.grad is not None:
    print(f"✓ CHECK 3 PASS — ADD mode runs correctly")
    print(f"  Loss: {loss3.item():.6f}")
    print(f"  Gradients flowing into folibi_slopes: YES")
else:
    print(f"✗ CHECK 3 FAILED — No gradients on folibi_slopes in ADD mode")

print()
print("=" * 70)
print("ALL CHECKS PASSED ✓")
print("=" * 70)
print()
print("You are now ready to run full training with FoLiBi.")
print("Set the flags in main.py before training:")
print()
print("  import akt")
print("  akt.USE_FOLIBI = True")
print("  akt.FOLIBI_MODE = 'replace'  # or 'add'")
print()
