#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output_dir=results/runtime-serial
optunahub_ref=9c08e2f981260bfe24fbce7d7ee9714c4bd482ea
n_trials=200
seeds=({42..46})

run_problem() {
    local experiment_name=$1 problem=$2 problem_kwargs=$3
    local sampler seed timeout
    local -a args=(
        --experiment-name "$experiment_name"
        --problem "$problem"
        --problem-kwargs "$problem_kwargs"
        --optunahub-ref "$optunahub_ref"
        --output-dir "$output_dir"
        --n-trials "$n_trials"
    )

    for sampler in gp tpe random; do
        for seed in "${seeds[@]}"; do
            .venv/bin/python -m experiments.run "${args[@]}" --sampler "$sampler" --seed "$seed"
        done
    done

    timeout=$(
        .venv/bin/python -m experiments.mean_runtime \
            "$output_dir/$experiment_name/gp_trial$n_trials" "$n_trials" "${seeds[@]}" |
            awk '{ printf "%.17g\n", 1.5 * $1 }'
    )
    printf '%s: BoTorchSampler timeout = %.2f s\n' "$experiment_name" "$timeout"
    for seed in "${seeds[@]}"; do
        .venv/bin/python -m experiments.run "${args[@]}" \
            --sampler botorch --seed "$seed" --timeout "$timeout"
    done
}

run_problem bbob/fn8_dim10_instance1 benchmarks/bbob \
    '{"function_id":8,"dimension":10,"instance_id":1}'
run_problem bbob_constrained/fn44_dim10_instance1 benchmarks/bbob_constrained \
    '{"function_id":44,"dimension":10,"instance_id":1}'
run_problem wfg/fn4_obj2_dim10_k4 benchmarks/wfg \
    '{"function_id":4,"n_objectives":2,"dimension":10,"k":4}'
run_problem wfg/fn4_obj3_dim10_k4 benchmarks/wfg \
    '{"function_id":4,"n_objectives":3,"dimension":10,"k":4}'
