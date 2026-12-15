<h1 align="center">
  <a href="https://github.com/kAIto47802/optuna-gp-sampler-tech-report">
    <img width="94%" height="13px" src="https://github.com/user-attachments/assets/12769944-6c48-4d6b-85a8-e457bba526a8" />
  </a>
  Optuna GPSampler: Fast yet High-Performing Gaussian Process-Based Bayesian Optimization
  <a href="https://github.com/kAIto47802/optuna-gp-sampler-tech-report">
    <img width="94%" height="9px" src="https://github.com/user-attachments/assets/54d12ccb-c5fb-4a6e-aa25-d9d6d1d567e7" />
  </a>
</h1>

<div align="center">
  <a href="https://www.python.org">
    <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue" alt="Python 3.12, 3.13, 3.14" />
  </a>
  <a href="https://arxiv.org/abs/2612.21793">
    <img src="https://img.shields.io/badge/arXiv-2612.21793-b31b1b.svg" alt="arXiv:2612.21793" />
  </a>
</div>
<br />

This repository contains the experiment and plotting code for the [Optuna GPSampler technical report](https://arxiv.org/abs/2612.21793).
`GPSampler` is implemented in [Optuna](https://github.com/optuna/optuna).

<h2 align="center">
  <div>📊 Reproducing the Results 📊</div>
  <a href="https://github.com/kAIto47802/optuna-gp-sampler-tech-report">
    <img width="80%" height="8px" src="https://github.com/user-attachments/assets/74f2e081-8a91-4683-960d-1929e4dbdbd1" />
  </a>
</h2>

### 1. Clone the Repository & Install Dependencies

```bash
git clone https://github.com/kAIto47802/optuna-gp-sampler-tech-report.git
cd optuna-gp-sampler-tech-report
uv sync --locked --python 3.13
```

### 2. Run the Experiments and Generate Figures

- Optimization performance (Figures 2 and 3)

  ```bash
  ./run_bbob_parallel.sh
  ./run_bbob_constrained_parallel.sh
  ./run_wfg_parallel.sh

  .venv/bin/python -m experiments.plot_average_rank --all-seeds --include-overall
  .venv/bin/python -m experiments.plot_feasibility
  ```

- Serial runtime comparison (Figure 4)

  ```bash
  ./run_runtime_serial.sh
  .venv/bin/python -m experiments.plot_runtime
  ```

- Kernel hyperparameter priors (Figure 5)

  ```bash
  .venv/bin/python -m experiments.run_prior_benchmark
  .venv/bin/python -m experiments.plot_prior_benchmark
  ```

- LogEHVI operators (Figure 6)

  ```bash
  .venv/bin/python -m experiments.run_fat_benchmark
  .venv/bin/python -m experiments.plot_fat_benchmark
  ```

- Asynchronous LogEI and qLogEI (Figure 7)

  ```bash
  .venv/bin/python -m experiments.run_q_benchmark
  .venv/bin/python -m experiments.plot_q_benchmark
  ```

### 3. Check the Results

Experiment outputs are saved in `results/` and generated PDFs in `figures/`.


<h2 align="center">
  <div>🔖 Citation 🔖</div>
  <a href="https://github.com/kAIto47802/optuna-gp-sampler-tech-report">
    <img width="80%" height="8px" src="https://github.com/user-attachments/assets/74f2e081-8a91-4683-960d-1929e4dbdbd1" />
  </a>
</h2>

```bibtex
@article{watanabe2026optunagpsampler,
  title   = {{Optuna GPSampler}: Fast yet High-Performing {Gaussian} Process-Based {Bayesian} Optimization},
  author  = {Watanabe, Shuhei and Baba, Kaito and Sawada, Eri and Wang, Yunzhuo and Ozaki, Yoshihiko and Shibata, Masashi},
  journal = {arXiv preprint arXiv:2612.21793},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.21793},
}
```
