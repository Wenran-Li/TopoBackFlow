#!/usr/bin/env bash

set -euo pipefail

ROOT=/scratch/$USER
PROJECT="$ROOT/TopoBackFlow_AAAI2027"

cd "$PROJECT/src"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

export FROZEN_CONDITION_DIR="$PROJECT/experiments/05_independent_confirmation"

export PAIRED_INFERENCE_SEED=2026
export FIX_SO3_SEED=1
export FIX_FINAL_TIME=1

export SSE_PAIR_MODE=correct
export SSE_PAIR_SCHEDULE=constant
export SSE_PAIR_SCALE=1.0
export SSE_PAIR_MIN=0.3

export CUDA_VISIBLE_DEVICES="${1:-0}"

E20="$ROOT/protein-frame-flow/ckpt/se3-fm/hallucination_pdb/2026-10-06_09-38-54/last.ckpt"

OUT="$PROJECT/results/02_rfdiffusion_comparison/topobackflow_generation"

PYTHON="$ROOT/conda_envs/fm/bin/python"

test -x "$PYTHON"
test -f "$E20"

"$PYTHON" -u -m experiments.inference_shared_conditions \
    inference.ckpt_path="$E20" \
    inference.num_gpus=1 \
    inference.samples.num_profiles=40 \
    inference.samples.samples_per_profile=1 \
    inference.interpolant.sampling.num_timesteps=100 \
    inference.predict_dir="$OUT" \
    inference.inference_subdir=TB_A_unknown \
    pdb_dataset.filter.max_num_res=512 \
    2>&1 | tee "$PROJECT/logs/TB_A_unknown_generation.log"

echo "SHARED CONDITION GENERATION COMPLETED"

