# Recovering Variable-Level Sensitivities in Controlled Koopman Models

Code and archived results for the AAAI 2027 paper by Amirhossein Ravari, Yuchen Hou, Mohsen Imani, Seyede Fatemeh Ghoreishi, Nathaniel D. Bastian, Tian Lan, and Mahdi Imani.

Paper: [link to be added]

## Environment

Python 3.11.9 with Jupyter. Versions used for the reported results:

| Package | Version | Needed for |
|---|---|---|
| numpy | 1.26.4 | all notebooks |
| matplotlib | 3.9.2 | all notebooks |
| torch | 2.2.0+cu121 | Benchmarks 2 and 3 |
| casadi | 3.7.2 | Benchmark 2 (plant integration and exact Jacobians) |
| joblib | 1.4.2 | Benchmark 1 repetitions, Benchmark 3 simulator notebooks |
| tep | 2.5.0 | Benchmark 3 simulator notebooks (Tennessee Eastman simulator from [jkitchin/tennessee-eastman-profbraatz](https://github.com/jkitchin/tennessee-eastman-profbraatz), pure-Python backend) |

Also required (versions were not recorded in the run logs):

| Package | Needed for |
|---|---|
| pandas | Benchmark 1 repetitions, Benchmark 3 |
| scipy | Benchmark 1 repetitions, Benchmark 3 seed study |
| pyreadr | Benchmark 3 (reads the `.RData` record) |
| tqdm | Benchmark 4 |

```bash
pip install numpy==1.26.4 matplotlib==3.9.2 casadi==3.7.2 joblib==1.4.2 pandas scipy pyreadr tqdm jupyter
pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
# tep (Tennessee Eastman simulator, pure-Python backend):
git clone https://github.com/jkitchin/tennessee-eastman-profbraatz.git
cd tennessee-eastman-profbraatz && pip install -e .
```

Benchmarks 2 and 3 ran on one NVIDIA A100 80GB GPU. Benchmarks 1 and 4 run on CPU.

## Layout and outputs

Figure and table numbers without "S" refer to the main paper; numbers with "S" refer to the supplementary material.

**`Benchmark1/`** designed additive system

| File | Produces |
|---|---|
| `Benchmark1.ipynb` (+ `.py`) | Reference run: Figure 1 (`figures/s2_ordering_horizon.pdf`), Tables S9 and S10, closed-form verification and cross-draw stability numbers (printed) |
| `Benchmark1_seeds_lag.ipynb` | Ten repetitions of the structured-ridge sweep and the trained model, and the L=1 versus L=2 lag test: Section 5.1, Tables S11 to S13. Results in `rebuttal_results/` |

**`Benchmark2_CSTR/`** CSTR reactor

| File | Produces |
|---|---|
| `CSTR_benchmarks.ipynb` (+ `.py`) | Reference run: Figure 2 (`koopman_cstr_recovery_combined.pdf`), Table 2, Tables S1 and S3 |
| `CSTR_multiseed.ipynb` | Ten paired runs against EDMDc: Section 5.2, Table S4. Results in `koopman_cstr_multiseed/run_325d97490dad95f9/summary/` |
| `koopman_cstr.pt`, `koopman_cstr_data.npz` | Reference model and data |

**`Benchmark3_TEP/Simulator/`** Tennessee Eastman, recovery run

| File | Produces |
|---|---|
| `Koopman_TEP_Simulator_clean.ipynb` (+ `.py`) | Reference run: Figure 3 (`koopman_tep_recovery_combined.pdf`), Table S5, simulator actuator probe (`koopman_tep_lambda_fd.npz`) |
| `Koopman_TEP_Simulator_clean_seedrep.ipynb` | Ten training seeds on the fixed dataset and a reproduction check of the reference run: Section 5.3, Table S6. Results in `seedrep_out/`, caches in `seedrep_cache/` |
| `tep_simdata_7dd346fa96.pkl` | Cached simulator dataset used by both notebooks |

**`Benchmark3_TEP/ClosedLoop/`** Tennessee Eastman, screening run

| File | Produces |
|---|---|
| `Koopman_TEP_Lag_pairwise.ipynb` (+ `.py`) | Figure 4 (`koopman_tep_threshold_deletion.pdf`), Tables S7 and S8 |
| `TEP_FaultFree_Training.RData` | Fault-free training record of Rieth et al. (2017) |

**`Benchmark4/`** correlated-variable stress test

| File | Produces |
|---|---|
| `Benchmark4.ipynb` (+ `.py`) | Tables S14 and S15, `figures/s5_leakage_scale.pdf` |

Table 1 and Tables S16 to S18 list the settings used in these notebooks. All other reported numbers, including the closed-form verification errors, are printed in the notebook outputs. The `koopman_tep_threshold_deletion.pdf` in `Simulator/` is a diagnostic from the recovery run; Figure 4 is the one in `ClosedLoop/`.

## Running

- Run each notebook from its own folder. All paths are relative.
- Settings are constants near the top of each notebook: `D_BLOCK`, `WINDOW_L`, `SEED`, `OUT_PREFIX`. The simulator notebooks select their data with `DATA_SOURCE` (`'simulator'` by default, or `'rieth'`, which reads `RDATA_PATH`). The closed-loop notebook reads `RDATA_PATH`.
- The three repetition notebooks resume: rerunning their run cell reads finished runs from the output folders and continues.
- In `Koopman_TEP_Simulator_clean_seedrep.ipynb`, the seed study starts at the section "Seed-variability study", which lists the execution order. Keep the file name: the notebook checks its own source against that file.
- To reproduce the reported TEP numbers, load the cached dataset `tep_simdata_7dd346fa96.pkl` rather than regenerating it.
- Each `.py` file is an nbconvert export of the notebook beside it.

## Naming

Filenames predate the benchmark renumbering: `s2_*` and "System S2" mean Benchmark 1, and `s5_*` and "System S5" mean Benchmark 4. In the CSTR notebooks, `prop2` is the reported proposed model (singleton blocks plus two selected pair blocks).

## License

The code is released under the MIT License (see `LICENSE`). `Benchmark3_TEP/ClosedLoop/TEP_FaultFree_Training.RData` is the fault-free record of Rieth et al. (2017) and keeps its original terms.
