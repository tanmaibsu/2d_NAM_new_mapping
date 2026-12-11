"""
Compare old decoded results (decoded_results/<stem>_node_X_Y_decoded_ior.csv)
with new ones (decoded_results/<stem>_new_node_X_Y_ior.csv) for the 4 Encoded_wetlabs files.

Run from the repo root:
    python3 compare_wetlab_results.py
"""
import csv
import os

RESULTS_DIR = "decoded_results"

PAIRS = [
    {
        "label": "2025-09-12 one-pot",
        "old_01": "2025-09-12-one-pot_locs_filt_adrift_match_info_1232_node_0_1_decoded_ior.csv",
        "old_23": "2025-09-12-one-pot_locs_filt_adrift_match_info_1232_node_2_3_decoded_ior.csv",
        "new_01": "2025-09-12-one-pot_locs_filt_adrift_match_info_1232_new_node_0_1_ior.csv",
        "new_23": "2025-09-12-one-pot_locs_filt_adrift_match_info_1232_new_node_2_3_ior.csv",
    },
    {
        "label": "2025-09-26 one-pot-3",
        "old_01": "2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148_node_0_1_decoded_ior.csv",
        "old_23": "2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148_node_2_3_decoded_ior.csv",
        "new_01": "2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148_new_node_0_1_ior.csv",
        "new_23": "2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148_new_node_2_3_ior.csv",
    },
    {
        "label": "2026-01-06 one-pot-3-repeat",
        "old_01": "2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501_decoded_node_0_1.csv",
        "old_23": "2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501_decoded_node_2_3_ior.csv",
        "new_01": "2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501_new_node_0_1_ior.csv",
        "new_23": "2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501_new_node_2_3_ior.csv",
    },
    {
        "label": "4NOP2",
        "old_01": "4NOP2_locs_filt_adrift_match_info_1158_node_0_1_decoded_ior.csv",
        "old_23": "4NOP2_locs_filt_adrift_match_info_1158_node_2_3_decoded_ior.csv",
        "new_01": "4NOP2_locs_filt_adrift_match_info_1158_new_node_0_1_ior.csv",
        "new_23": "4NOP2_locs_filt_adrift_match_info_1158_new_node_2_3_ior.csv",
    },
]


def load_stats(path):
    """Return (total, successes, success_rate) or None if file missing."""
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        return (0, 0, 0.0)
    total = len(rows)
    # handle both 'success' and ' success' column names (leading space artifact)
    success_col = next((k for k in rows[0] if k.strip() == "success"), None)
    if success_col is None:
        successes = 0
    else:
        successes = sum(1 for r in rows if r[success_col].strip() == "1")
    rate = successes / total * 100 if total else 0.0
    return (total, successes, rate)


def fmt(stats):
    if stats is None:
        return "FILE MISSING"
    total, successes, rate = stats
    return f"{successes}/{total} ({rate:.1f}%)"


print(f"{'Dataset':<30} {'Node pair':<10} {'Old result':<30} {'New result':<30}")
print("-" * 100)

for p in PAIRS:
    for suffix, old_key, new_key in [("0,1", "old_01", "new_01"), ("2,3", "old_23", "new_23")]:
        old_path = os.path.join(RESULTS_DIR, p[old_key])
        new_path = os.path.join(RESULTS_DIR, p[new_key])
        old_stats = load_stats(old_path)
        new_stats = load_stats(new_path)
        label = p["label"] if suffix == "0,1" else ""
        print(f"{label:<30} {suffix:<10} {fmt(old_stats):<30} {fmt(new_stats):<30}")

print()
print("Old = previous run (all origamis, no fn+fp filter)")
print("New = updated code (fn+fp <= 9 filter, --scheme first_two/last_two)")
