---
name: project-simulation
description: Simulation class for encode/decode testing of random binary strings with error injection
metadata:
  type: project
---

`error_correction/simulation.py` — `Simulation` class (inherits `Origami`).

Generates random binary strings, splits into origami nodes, encodes each node,
injects random bit-flip errors, decodes, and writes per-node results to CSV.

**Why:** Created to benchmark decoder correctness and error-correction capacity
across random inputs rather than only real wetlab data.

**How to apply:** Use `Simulation.run(num_trials, bits_per_string, max_errors_per_node, output_csv)`
for bulk testing. Run standalone via `python simulation.py -n 10 -b 100 -e 3 -o results.csv`.

CSV columns: trial_id, node_idx, data_bits_per_origami, original_data, encoded_stream,
num_errors, error_positions (JSON list), received_stream, decoded_data, decoded_index,
success (0/1), decode_time_s.
