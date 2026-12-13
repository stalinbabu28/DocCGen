# First steps of vm/full_valid_p0_queue.txt; run_queue.sh runs this before the test suite and any job.
# If it fails no job is run, and its last output line is the reason in the queue summary.
# PY and DOCCGEN_MODEL_PATH come from run_queue.sh.
set -euo pipefail
# Writes WEIGHTS_SHA256.json beside the model if it is missing; otherwise re-hashes and compares.
"$PY" -B -m scripts.hash_weights --model "$DOCCGEN_MODEL_PATH"
# --allow-existing: a re-run after a preemption finds its own outputs.
"$PY" -B -m evaluation.pilot_preflight --full-valid --allow-existing \
    --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5
