# Robotic Cell Problem — CP and DIDP

This repository contains constraint programming (IBM CP Optimizer) and
domain-independent dynamic programming (DyPDL / CABS) models for the robotic
cell problem with a fixed job order. Results are compared with the specialized
DP algorithm of Minoli and Righini.

## Code organization

**`models/`** — solver implementations.

- `models/cp/robotic_cell_cp.py` — CP Optimizer interval model  
- `models/cp/run_cp.py` — runs CP on selected instances and writes results  
- `models/cp/plot_cactus.py` — cactus plot comparing CP, DIDP, and published DP  
- `models/didp/robotic_cell_didp.py` — DyPDL / DIDP model  
- `models/didp/run_didp.py` — runs DIDP and writes results  

**`instance/`** — problem data.

- `paper_sample_instance.txt` — toy instance from the paper  
- `instance_reader.py` — shared instance parser  
- `benchmarks/` — D1 instances used in our runs, plus the authors’ published
  DP result CSVs (full datasets:
  [Minoli & Righini](https://github.com/alessandro-minoli/DP_for_RCP_with_a_fixed_job_processing_order))

Our experiments use dataset D1, seed_00 only, with
\(m \in \{4,6,8,10,12,14\}\) and \(n \in \{4,6,\ldots,30\}\) (84 instances).
Those 84 files are checked in under `instance/benchmarks/dataset_D1/`.

Instance format (same as the authors’ repository):

```
m
n
processing times (m rows × n columns)
travel times ((m+2) × (m+2), including source and sink)
```

**`results/`** — raw output from the solvers.

- `results/cp/` and `results/didp/` each contain a summary CSV, a `logs/`
  directory (one log file per instance), and a `plots/` directory for the
  split plots  
- `results/plots/` contains the cactus comparison plot  

CP and DIDP were run with a 600-second time limit on a MacBook Air (M2, 16 GB).
DP times used in the comparison are the published values and were obtained on
different hardware.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

IBM CPLEX Studio / CP Optimizer is required for the CP model.

## Running experiments

```bash
.venv/bin/python models/cp/run_cp.py 600 --m 4,6,8,10,12,14
.venv/bin/python models/didp/run_didp.py 600 --m 4,6,8,10,12,14

# rebuild plots from existing CSVs
.venv/bin/python models/cp/run_cp.py 600 --m 4,6,8,10,12,14 --plot-only
.venv/bin/python models/didp/run_didp.py 600 --m 4,6,8,10,12,14 --plot-only

.venv/bin/python models/cp/plot_cactus.py
```
