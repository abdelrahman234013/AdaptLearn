"""
EXAMPLE: How to modify main.py to activate FoLiBi.

Just add these 2 lines at the TOP of main.py, right after the imports,
BEFORE any model is created.
"""

# ============================================================
# ADD THESE 2 LINES AT THE TOP OF main.py (after other imports)
# ============================================================

import akt
akt.USE_FOLIBI = True           # Enable FoLiBi
akt.FOLIBI_MODE = "replace"     # Use "replace", "add", or "only"

# ============================================================
# Then run main.py normally as usual:
#   python main.py --dataset assist2009_pid --model akt_pid
#
# The rest of main.py stays EXACTLY THE SAME — no other changes needed.
# ============================================================
