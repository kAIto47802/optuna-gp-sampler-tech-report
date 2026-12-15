#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

parallel_jobs=64
botorch_parallel_jobs=8
problem=benchmarks/wfg
optunahub_ref=9c08e2f981260bfe24fbce7d7ee9714c4bd482ea

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1

.venv/bin/python -c 'import sys, optunahub; optunahub.load_module(sys.argv[1], ref=sys.argv[2])' \
    "$problem" "$optunahub_ref"

run_samplers() {
    local jobs=$1 last_seed=$2
    shift 2
    local fn_id n_objectives dim sampler seed

    for fn_id in {1..9}; do
        for n_objectives in 2 3; do
            for dim in 6 10 20; do
                for sampler in "$@"; do
                    for ((seed=42; seed<=last_seed; seed++)); do
                        printf '%s\0' \
                            --problem "$problem" \
                            --problem-kwargs "{\"function_id\":$fn_id,\"n_objectives\":$n_objectives,\"dimension\":$dim,\"k\":4}" \
                            --experiment-name "wfg/fn${fn_id}_obj${n_objectives}_dim${dim}" \
                            --sampler "$sampler" \
                            --n-trials 200 \
                            --optunahub-ref "$optunahub_ref" \
                            --seed "$seed"
                    done
                done
            done
        done
    done | xargs -0 -r -n 14 -P "$jobs" .venv/bin/python -u -m experiments.run
}

run_samplers "$parallel_jobs" 61 gp tpe random
run_samplers "$botorch_parallel_jobs" 46 botorch
