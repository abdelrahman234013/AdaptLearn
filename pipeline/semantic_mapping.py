"""
Semantic mapping script.

Task 1 — Build AKT skill_id -> skill_name mapping from the raw ASSISTments
          data and save to results/skill_id_mapping.json.

Task 2 — Enrich weakness_profiles.csv with human-readable skill names,
          filter to weak rows only, save to results/weakness_profiles_named.csv.

Task 3 — Print summary to console.
"""
import os
import json
import csv
import pandas as pd
from collections import defaultdict

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RAW_CSV     = r"C:\Users\bidog\Desktop\Graduation Project\gp-backend\notebooks\skill_builder_data_corrected_collapsed.csv"
PROFILES_CSV   = os.path.join(BASE_DIR, "results", "weakness_profiles.csv")
MAPPING_JSON   = os.path.join(BASE_DIR, "results", "skill_id_mapping.json")
NAMED_CSV      = os.path.join(BASE_DIR, "results", "weakness_profiles_named.csv")

os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)


# ---------------------------------------------------------------------------
# Task 1 — Build skill ID mapping
# ---------------------------------------------------------------------------

def build_skill_mapping(raw_csv_path):
    """
    Walk raw CSV row by row, track unique skill_id values in first-appearance
    order, and assign sequential AKT internal IDs starting from 1.

    Returns
    -------
    mapping : dict  {str(akt_id): skill_name}
    """
    seen = {}          # compound_skill_id -> akt_internal_id
    id_to_name = {}    # akt_internal_id  -> skill_name
    counter = 1

    with open(raw_csv_path, encoding='utf-8', errors='replace', newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            compound_id = row.get('skill_id', '').strip()
            name        = row.get('skill_name', '').strip()

            if not compound_id:          # blank skill_id row — skip
                continue
            if not name:
                name = "Unknown Skill"

            if compound_id not in seen:
                seen[compound_id] = counter
                id_to_name[counter] = name
                counter += 1

    # Build the final JSON-ready dict keyed by string AKT ID
    mapping = {str(akt_id): name for akt_id, name in id_to_name.items()}
    return mapping


print("[1/3] Building skill ID mapping...")
mapping = build_skill_mapping(RAW_CSV)

with open(MAPPING_JSON, 'w', encoding='utf-8') as fh:
    json.dump(mapping, fh, indent=2, ensure_ascii=False)

print(f"  Total unique AKT skill IDs mapped: {len(mapping)}")
print(f"  Saved to {MAPPING_JSON}")


# ---------------------------------------------------------------------------
# Task 2 — Enrich weakness profiles
# ---------------------------------------------------------------------------

print("\n[2/3] Enriching weakness profiles...")

profiles = pd.read_csv(PROFILES_CSV, encoding='utf-8')

# Add skill_name by looking up each skill_id in the mapping.
# skill_id in the CSV is an integer (1-110); mapping keys are strings.
profiles['skill_name'] = profiles['skill_id'].apply(
    lambda sid: mapping.get(str(int(sid)), "Unknown Skill")
)

# Keep only rows where is_weak == True
weak = profiles[profiles['is_weak'] == True].copy()

# Sort: student_id asc, avg_mastery_prob asc (weakest first per student)
weak = weak.sort_values(['student_id', 'avg_mastery_prob'],
                        ascending=[True, True]).reset_index(drop=True)

# Reorder columns
weak = weak[['student_id', 'skill_id', 'skill_name',
             'avg_mastery_prob', 'attempt_count',
             'recent_avg_mastery', 'early_avg_mastery', 'is_weak']]

weak.to_csv(NAMED_CSV, index=False, encoding='utf-8')
print(f"  Weak pairs saved: {len(weak)}")
print(f"  Saved to {NAMED_CSV}")


# ---------------------------------------------------------------------------
# Task 3 — Summary
# ---------------------------------------------------------------------------

print("\n[3/3] Summary")
print("=" * 58)

total_mapped_skills   = len(mapping)
total_weak_students   = weak['student_id'].nunique()
total_weak_pairs      = len(weak)

top10_names = (
    weak.groupby('skill_name')
        .size()
        .sort_values(ascending=False)
        .head(10)
)

# Five sample students
sample_students = weak['student_id'].unique()[:5]
sample_rows = weak[weak['student_id'].isin(sample_students)]

print(f"  Total unique skills in mapping:      {total_mapped_skills}")
print(f"  Students with >= 1 weak skill:       {total_weak_students}")
print(f"  Total weak (student, skill) pairs:   {total_weak_pairs}")

print("\n  Top 10 most common weak skill names:")
for skill_name, count in top10_names.items():
    print(f"    {count:>4d}  {skill_name}")

print("\n  Sample — 5 students with weak skills:")
for sid in sample_students:
    rows = sample_rows[sample_rows['student_id'] == sid]
    skills_str = ", ".join(
        f"[{r.skill_id}] {r.skill_name} ({r.avg_mastery_prob:.2f})"
        for _, r in rows.iterrows()
    )
    print(f"    Student {sid}: {skills_str}")

print("=" * 58)
