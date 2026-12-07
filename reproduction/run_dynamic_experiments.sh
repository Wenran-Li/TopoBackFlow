#!/usr/bin/env bash

set -euo pipefail

ROOT=/scratch/$USER
PROJECT="$ROOT/TopoBackFlow_AAAI2027"

source "$ROOT/conda_envs/fm/bin/activate"

cd "$PROJECT/src"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

E20="$ROOT/protein-frame-flow/ckpt/se3-fm/hallucination_pdb/2026-10-06_09-38-54/last.ckpt"

export PAIRED_INFERENCE_SEED=2026
export FIX_SO3_SEED=1
export FIX_FINAL_TIME=1
export SSE_PAIR_MIN=0.3

RESULTS="$PROJECT/results/01_model_improvement"

mkdir -p "$RESULTS" "$PROJECT/logs"

run_exp() {
    local ID="$1"
    local SCHEDULE="$2"
    local SCALE="$3"
    local GPU="$4"

    export CUDA_VISIBLE_DEVICES="$GPU"
    export SSE_PAIR_SCHEDULE="$SCHEDULE"
    export SSE_PAIR_SCALE="$SCALE"

    echo "=========================================="
    echo "Experiment: $ID"
    echo "Schedule: $SCHEDULE"
    echo "Scale: $SCALE"
    echo "GPU: $GPU"
    echo "=========================================="

    {
        echo "checkpoint=$E20"
        echo "schedule=$SCHEDULE"
        echo "scale=$SCALE"
        echo "scale_min=$SSE_PAIR_MIN"
        echo "paired_seed=$PAIRED_INFERENCE_SEED"
        echo "fix_so3_seed=$FIX_SO3_SEED"
        echo "fix_final_time=$FIX_FINAL_TIME"
        echo "num_profiles=40"
        echo "samples_per_profile=1"
        echo "num_timesteps=100"
    } > "$PROJECT/logs/${ID}_settings.txt"

    python -m experiments.inference_se3_flows \
        inference.ckpt_path="$E20" \
        inference.num_gpus=1 \
        inference.samples.num_profiles=40 \
        inference.samples.samples_per_profile=1 \
        inference.interpolant.sampling.num_timesteps=100 \
        inference.predict_dir="$RESULTS" \
        inference.inference_subdir="$ID" \
        pdb_dataset.filter.max_num_res=512 \
        2>&1 | tee "$PROJECT/logs/${ID}.log"
}

run_exp "$@"
