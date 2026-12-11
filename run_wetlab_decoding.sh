#!/bin/bash
# Decode all 4 files in Encoded_wetlabs/ with the updated code.
# Results are saved with _new_ prefix to avoid overwriting existing ones.
# Run from the repo root: bash run_wetlab_decoding.sh

set -euo pipefail
cd "$(dirname "$0")"
source dnam/bin/activate

DECODER="error_correction/decode.py"
REF="reference_origamis_4_nodes.txt"
OUT="decoded_results"

FILES=(
    "Encoded_wetlabs/2025-09-12-one-pot_locs_filt_adrift_match_info_1232.csv"
    "Encoded_wetlabs/2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148.csv"
    "Encoded_wetlabs/2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501.csv"
    "Encoded_wetlabs/4NOP2_locs_filt_adrift_match_info_1158.csv"
)

STEMS=(
    "2025-09-12-one-pot_locs_filt_adrift_match_info_1232"
    "2025-09-26-one-pot-3_locs_filt_adrift_match_info_1148"
    "2026-01-06-One-pot_3_repeat_locs_filt_adrift_match_info_1501"
    "4NOP2_locs_filt_adrift_match_info_1158"
)

for i in "${!FILES[@]}"; do
    f="${FILES[$i]}"
    stem="${STEMS[$i]}"

    echo "===== $stem ====="

    echo "  [nodes 0,1 | scheme=first_two]"
    python3 "$DECODER" \
        -bulk "$f" \
        -o "${OUT}/${stem}_new_node_0_1" \
        -pn 24 \
        --scheme first_two \
        --nodes 0,1 \
        --reference_file "$REF" \
        --mode wetlab

    echo "  [nodes 2,3 | scheme=last_two]"
    python3 "$DECODER" \
        -bulk "$f" \
        -o "${OUT}/${stem}_new_node_2_3" \
        -pn 24 \
        --scheme last_two \
        --nodes 2,3 \
        --reference_file "$REF" \
        --mode wetlab

    echo "  Done: $stem"
done

echo "All decoding jobs complete."
