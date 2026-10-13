![CORDEL — programs on a line](docs/cordel_banner.png)

# CORDEL

`python -m cordel.search`

LLM-guided program search for natural orbital functionals. A language model
writes a candidate functional as Python source, the candidate is fitted and
scored against reference 2-RDM data, and the survivors are hung back on the line
to seed the next prompt.

## The pipeline

| Step | What happens |
|---|---|
| **Propose** | An LLM is shown a handful of the best programs so far and writes a new body for `g`. |
| **Evaluate** | The body is compiled and run. Its free constants are fitted, the 2-RDM is reconstructed, and the candidate is scored. Anything that fails to run, to fit, or to stay N-representable is rejected. |
| **Select** | Scored programs enter an island population, clustered by score so that distinct forms survive next to each other. |
| **Evolve** | Prompts are built from sampled islands; weak islands are periodically reset from the best programs of the strong ones. |

Eight islands, two programs per prompt, four samples per prompt, weak islands
reset every 20 prompts (`cordel/config.py`).

## What is searched

The evolved function maps a pair of natural orbital occupations to the three
cumulant blocks of the 2-RDM:

```python
@cordel.evolve
def g(a: np.ndarray, b: np.ndarray, params: np.ndarray) -> tuple:
    return (params[0] * a, params[1] * b, params[2] * (a + b))
```

`a` and `b` are the occupations `n_p`, `n_q`; the three returned arrays are the
`J` (ppqq), `K` (pqqp) and `L` (pqpq) blocks. The LLM writes only the functional
*form* — the five entries of `params` are fitted numerically per candidate
(Powell, 16 restarts), so two candidates are compared at their own optima.

Scoring combines the elementwise block error with penalties on the inequality
bounds, on the trace of the reconstructed 2-RDM and on its most negative
eigenvalue. The **D condition** (`D ⪰ 0`) is on top of that a hard filter: a
candidate whose `D` is not positive semidefinite within tolerance scores `-inf`
and is rejected outright, with `REJECTED: D not positive semidefinite` fed back
to the model as part of the next prompt.

Reference data come from a PySCF bond-length scan, either FCI or DOCI
(`--nof-method`). DOCI is seniority-zero, the regime in which the J/K/L ansatz is
exact.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-nof.txt
pip install -e .
```

Then install whichever backend you use: `vllm` for a local model, `anthropic`
for `--backend claude`, or nothing at all for `--backend ollama`, which talks to
an Ollama server over HTTP.

## Run

The smallest useful run — H2 in a minimal basis, a local Ollama model, starting
from the dummy body so the search has to find the form itself:

```bash
python -m cordel.search --nof-molecule H2 --nof-basis sto-3g --nof-seeds minimal --max-samples 200
```

A DOCI run on N2 with a local vLLM model:

```bash
python -m cordel.search --nof-molecule N2 --nof-basis sto-6g --nof-method doci --backend vllm --model /path/to/model --max-model-len 16384 --max-tokens 8192 --max-samples 200
```

Fitting one functional to several molecules at once — one set of `params` for
all of them:

```bash
python -m cordel.search --nof-molecule H2 N2 --nof-basis sto-6g --nof-method doci --backend claude --max-samples 200
```

Flags worth knowing:

| Flag | Meaning |
|---|---|
| `--nof-molecule` | one or more of H2, H4_2H2, H4_linear, H4_rectangular, H6_linear, Li2, LiH, N2 |
| `--nof-method {fci,doci}` | reference wavefunction for the scan |
| `--nof-seeds {minimal,strong}` | `minimal` starts from the dummy body; `strong` seeds the islands with the known form |
| `--nof-n-geom`, `--nof-rmin/rmax` | the bond-length grid |
| `--nof-data-dir` | read a precomputed scan instead of running PySCF here |
| `--nof-inter` | also predict blocks between orbitals of different pairs |
| `--max-samples`, `--target-score` | stopping conditions |
| `--save-dir` | defaults to `nof_results/<molecule>_<basis>_<seeds>_<time>` |

`--backend {ollama,vllm,claude}` selects the model; `run_nof_gptoss.sh` is a
worked SLURM example for a single-GPU vLLM run.

## Output

Each run writes a directory containing:

```
best_functions_<stamp>.py     top programs, with scores and fitted params
evaluations_<stamp>.jsonl     every candidate, scored or rejected
run_config_<stamp>.json       the full run configuration
nof_settings.json             the reference-data settings
prompts.log                   what the model was actually shown
energy_vs_R.png               energy of the best functional along the scan
search_trajectory.png         score against iteration
cumulant_{J,K,L}/             per-element fits of the three blocks
```

Three scripts work on any run directory after the fact:

```bash
python plot_search.py <run_dir> <iteration>          # one candidate's form and fit
python plot_energy_pair.py <run_dir> --iterations A B # energy curves, two candidates
python hof_energies.py <run_dir>                     # energies of the top programs
```

Reference scans are cached under `scan_cache/`, so repeated runs on the same
molecule and basis do not recompute the FCI or DOCI data.
