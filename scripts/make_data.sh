#!/usr/bin/env bash
# scripts/make_data.sh
# Generate synthetic supply chain datasets for seeds 42, 43, 44 using default parameters.
set -euo pipefail

# Determine repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Detect python executable (prefer active venv, then local .venv, then python3)
if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${REPO_ROOT}/.venv/bin/python3" ]]; then
    PYTHON="${REPO_ROOT}/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    echo "Error: Python 3 executable not found." >&2
    exit 1
fi

echo "================================================================="
echo "GraphSense Synthetic Supply Chain Dataset Generation"
echo "Python interpreter: ${PYTHON}"
echo "Repository root:    ${REPO_ROOT}"
echo "================================================================="

SEEDS=(42 43 44)

for SEED in "${SEEDS[@]}"; do
    OUT_DIR="data/seed_${SEED}"
    echo ""
    echo "-----------------------------------------------------------------"
    echo "Generating dataset for seed ${SEED} into ${OUT_DIR}..."
    echo "-----------------------------------------------------------------"
    "${PYTHON}" generate_synthetic_supply_chain.py \
        --out_dir "${OUT_DIR}" \
        --seed "${SEED}"
    echo "Completed seed ${SEED}."
done

echo ""
echo "================================================================="
echo "All datasets generated successfully in data/seed_42, data/seed_43, data/seed_44."
echo "================================================================="

