# QCeNN-MI

**Quantum matrix inverse action, Chebyshev-LCU circuits, and QCeNN simulator benchmarks.**

[![Quantum simulator validation](https://github.com/vtavakkoli/QCeNN-MI/actions/workflows/quantum-feasibility.yml/badge.svg)](https://github.com/vtavakkoli/QCeNN-MI/actions/workflows/quantum-feasibility.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: Research Attribution and Citation 1.0](https://img.shields.io/badge/License-Research%20Citation%201.0-orange.svg)](LICENSE)

QCeNN-MI is a research toolkit for static and time-varying matrix inversion.
It provides coherent quantum inverse-action circuits, hybrid quantum cellular
nonlinear network experiments, and reproducible accuracy and resource audits.
The coherent circuit produces a state proportional to `M⁻¹b`, conditioned on
ancilla success; a complete classical inverse requires additional readout.

**License and citation:** This project uses the [QCeNN-MI Research Attribution and Citation License 1.0](LICENSE). **Attribution is required before use**, including internal research use; public software or products must credit the project, and scholarly/public reports of results must cite it. See [Citation and license](#citation-and-license) and [CITATION.cff](CITATION.cff).

**Status:** validated on simulators for the documented test families. Physical
quantum-device execution and end-to-end quantum advantage remain unverified.

## Capabilities

| Component | Implemented scope | Execution model |
|---|---|---|
| Local QCeNN cells and shared interaction templates | Real 2×2 and 4×4 matrices | Variational quantum circuits with classical optimization and readout scaling |
| Stateful tracking and polynomial correction | Changing small matrices; block-hybrid 10×10 and 100×100 cases | Quantum circuit parameters plus classical prediction and correction |
| Recurrent quantum channel | Small real nonsingular matrices, including order 10 | Data remains quantum through all updates; coherent environments or device resets, without classical iterate feedback |
| Recurrent scaling and dynamics | Configurable orders 10, 100 and 1000 | Exact reduced-density channel simulation, logical update noise, archived inputs and x1 convergence figures; circuit cross-checks through order 10 |
| Coherent inverse action | Neumann-LCU and compact Chebyshev-LCU constructions | Postselected quantum operation with classical dense spectral input encoding |
| Large ideal-simulation audits | Matrix orders 10, 100, and 1000; full-operator precision checks at order 1000 | Structured statevector simulation with smaller native-circuit cross-checks |
| Temporal robustness audits | Orders 2, 10, 100, and 1000 | Refreshed snapshots, delayed updates, acquisition error, and rank-loss rejection |
| Hardware preparation | Orders 2, 4, 10, and 100 | Native-gate compilation, QPY exports, and synthetic-noise simulation |


## Publication-strengthening experiments (time-varying Chebyshev)

A separate [submission-revision guide](docs/publication-strengthening-2026.md)
documents the matched **resident versus restarted** Chebyshev experiment and a
postselected **direct one-shot** comparator. These methods use a matched
per-snapshot primitive-oracle query ceiling; only resident/restarted directly
share unconditional CPTP output semantics. The one-shot comparator additionally
reports postselection probability and expected per-accepted-state queries.

```bash
# Requires the project's locked environment (including NumPy and Qiskit)
python -m qcenn_mi.temporal_chebyshev_publication --output-dir artifacts/temporal-full
python -m qcenn_mi.phase_bias_audit --output-dir artifacts/phase-bias
python -m qcenn_mi.publication_preflight --repository . \
  --evidence artifacts/temporal-full --output artifacts/submission-preflight.json
```

[The dedicated CI workflow](.github/workflows/temporal-publication.yml)
runs regression tests, the matched grid, phase-bias checks and archive hashing,
then uploads a version-specific artifact. Reduced-channel simulation is *not*
large native-gate execution. The recovered and revised editable LaTeX master is now in
[manuscript/QCeNN_MI.tex](manuscript/QCeNN_MI.tex), with its companion
[LaTeX supplement](manuscript/QCeNN_MI_Supplement.tex). The compiled
19-page main PDF and five-page supplement were rendered separately for
the downloadable revision package. Figure/photo assets are retained in that
package rather than adding binary paper assets to the code repository.
The publication preflight still requires an exact PDF, complete asset tree,
author approvals and manual review; passing tests cannot grant editorial sign-off.

## Final publication validation without Docker (Linux / WSL2)

The recommended final-science runner uses **the Python virtual environment you
invoke**, including `.venv-qcenn/bin/python`. Docker is not required.
Python 3.12 uses the exact tested `requirements.lock` for scientific replay;
other Python versions (3.11+) install/check compatible project dependencies
and record the interpreter and package versions as a non-identical reproduction.
The runner creates a virtual environment only when launched outside one.
**Uncommitted and untracked local changes no longer block a run**; they are
left unchanged. The result records Git HEAD, the working-tree status, a
SHA-256 fingerprint of actual source bytes, and a frozen source ZIP. Editing
source files *while an experiment is running* still fails integrity checks.
It runs the existing
full or smoke simulator suite, checks the 96-case matched resident/restarted
experiment and QSP phase/noise-bias audit, compares against historical static
results, verifies the LaTeX table and checksums, and produces separate experiment
ZIP archives.

```bash
git pull --ff-only
.venv-qcenn/bin/python -V
.venv-qcenn/bin/python scripts/run_publication_final.py --profile full
```

To retain the familiar detached invocation:

```bash
nohup .venv-qcenn/bin/python -u scripts/run_publication_final.py --profile full \
  --output-dir "artifacts/publication-python-$(date +%Y%m%d-%H%M%S)" \
  > publication-python.log 2>&1 < /dev/null &
```

Use `--profile smoke` for an integration test, and `--skip-install` to reuse
already installed dependencies without invoking pip. The runner automatically
detects the custom environment; `--venv .venv-qcenn` is optional. If your
Python version is not 3.12, this is a compatibility-checked scientific run
rather than an exact replay of the original 3.12 lock. If you have the separately downloaded full revised
manuscript source-and-PDF bundle, add
`--paper-dir ../qcenn-paper-assets/QCeNN_MI_Revision --require-paper`.
The `--compile-paper` option runs `pdflatex` locally; it requires the
**original licensed IEEE Access font files** from your own template package.
For backward compatibility, `bash scripts/run_publication_final.sh`
now simply launches the Python runner without calling Docker.

Outputs are recorded beneath `artifacts/publication-python-...` and include
`suite/validation.json`, `comparison/COMPARISON.md`,
`submission-preflight.json`, `FINAL_EVIDENCE.tar.gz`, and
`temporal-full.zip`, `phase-bias.zip`, `comparison.zip`.
A passed software integrity check is not QPU evidence or an IEEE Access
acceptance decision. See
[the native-Python CI workflow](.github/workflows/native-python-publication.yml).

## Recover interrupted native publication runs

The historical static comparison file at
`results/polynomial-access-validation/polynomial-summary.json` is **optional**.
If absent in a partial/sparse checkout, the runner still verifies the temporal
and finite-QSP evidence and the exact manuscript table. The JSON comparison
records `previous_static.status: not_available` and deliberately invents no
historical static counts. A supplied **explicit** historical path must exist.

To recover a partial publication run that already contains an integrity-verified
`suite`, `temporal-full`, and `phase-bias`:

```bash
git pull --ff-only
.venv-qcenn/bin/python -u scripts/run_publication_final.py \
  --profile full --skip-install --resume \
  --output-dir artifacts/publication-20261026-230619
```

`--resume` requires the existing `RUN.json`, verifies the full scientific
campaign and SHA-256 source snapshot, and skips only complete checksummed
stages. It does **not** delete or reinitialize previous evidence. If a
source file used by a scientific stage has changed, resuming is rejected.
Narrow runner/comparison/test/README repairs can be allowed, but both source
identities are recorded in `RUN.json` and the final checksum manifest;
such a recovered package is **not** a single-source replay. For strict
final-paper reproduction, rerun the complete suite under one clean source
revision after fixing any checkout problems.

## Total-cost break-even frontier (drift, noise, destructive-readout frequency)

A new **validation-selected, heldout-tested** study identifies conditions
under which resident Chebyshev filtering beats fresh Chebyshev preparation in
*total declared resource equivalents*, **only when both meet identical
accuracy and heldout coverage requirements**. It sweeps actual matrix/RHS
drift, per-query logical noise, destructive measurement interval and
preparation/compilation/oracle/reset/readout costs, with an explicit optional
small-circuit gate-count proxy. It also includes a postselected one-shot
comparator with charged expected retries.

```bash
.venv-qcenn/bin/python -m qcenn_mi.total_cost_phase_diagram \
  --smoke --output-dir artifacts/total-cost-smoke

.venv-qcenn/bin/python -m qcenn_mi.total_cost_phase_diagram \
  --size 2 --condition 10 --horizon 12 --query-budget 256 \
  --drifts 0 0.01 0.05 0.2 0.6 \
  --noises 0 0.000001 0.00001 0.00002 0.00005 0.0001 \
  --intervals 0 1 3 6 \
  --output-dir artifacts/total-cost-kappa10
```

The study writes per-condition `summary.csv`, detailed `result.json`,
`REPORT.md` and SHA-256 `MANIFEST.json`; it never overwrites evidence.
You can optionally append `--total-cost-study` to the existing publication
runner for its dedicated stage and archive. **The total-cost weights are
illustrative and the score is computed from exact classical density simulations;
no finite-shot certification, physical QPU speedup, or device latency is
demonstrated.** Read the full methodology, exact break-even inequality,
destructive-replay accounting, and native-proxy caveats in
[docs/total-cost-phase-diagram.md](docs/total-cost-phase-diagram.md).

## Extended tracking theorem and native-gate limitations

The publication script additionally runs two **independent** research modules:

- `qcenn_mi.extended_tracking_benchmark`: five matrix/RHS families,
  multiple horizons and seeds, slow/abrupt drift and logical-noise slices,
  matched resident/restarted/direct comparisons, bootstrap intervals
  over whole trajectories, and certified degree/drift/noise target-infidelity
  bounds. The module also charges the extra repeated preparations required
  to read a persistent state destructively at multiple snapshots.
- `qcenn_mi.native_limitation_audit`: explicit finite-QSP signal circuits,
  native `rz/sx/x/cx` compilation, CX counts/depth, initial reference-state
  gates, dense spectral preprocessing, and Aer simulations with **synthetic**
  gate-local depolarizing errors for selected tiny circuits. The hypothetical
  readout-error model is *not* an implemented tomography experiment.

Run on Linux/WSL2 with the selected Python environment:

```bash
.venv-qcenn/bin/python -m qcenn_mi.extended_tracking_benchmark \
  --output-dir artifacts/extended-tracking --smoke
.venv-qcenn/bin/python -m qcenn_mi.native_limitation_audit \
  --output-dir artifacts/native-limitations --smoke

# For full investigations, omit --smoke and use fresh output directories.
# The top-level publication runner executes both automatically.
```

The theorem is added to `manuscript/QCeNN_MI.tex`. The central bound is
on **target infidelity**, not a claim of contraction for arbitrary trace
distance, and improves the *resident upper certificate* over the fresh one
only when prior certified error plus projector drift is below the fresh
reference error. This does not establish actual uniform resident superiority.
The original 96-case table is retained for reproducibility. The extended
full factorial benchmark has now completed successfully on Python 3.12:
**2,880 paired configurations, 25,920 snapshots per method**, with resident
versus fresh wins/ties/losses **608 / 2,271 / 1** and snapshot pass counts
**7,254 / 3,653 / 7,530** for resident/fresh/one-shot. The result is sensitive
to logical noise; at probabilities 1e-4 and 1e-3 the matched pass-count
differences vanish. The corresponding [full independent evidence ZIP artifacts
and CI audit](https://github.com/vtavakkoli/QCeNN-MI/actions/runs/40408826555)
also contain compiled small native gates and synthetic Aer noise tests.

The independently verified full native gates have CX/depth:
N=2, kappa=2: 380/867; N=2, kappa=10: 1,238/3,067;
N=4, kappa=2: 1,782/3,816; N=4, kappa=10: 6,424/14,134.
These numbers measure the small compiled circuits only, not physical QPU
performance. The manuscript LaTeX has been updated with the audited full
results, but **has not been recompiled into a submission PDF**. Rebuild
and visually inspect it, verify article length and journal requirements,
and obtain human author sign-off before submitting.

## Run the complete validation suite

Docker Engine and Compose v2 run all unit tests and default simulator campaigns:

```bash
git clone https://github.com/vtavakkoli/QCeNN-MI.git
cd QCeNN-MI
python docker/reproduce.py --profile full
```

The 23 full-profile stages cover compilation, lint, unit tests, hybrid solvers, coherent
circuits, scaling, precision, theoretical bounds, temporal dynamics, and hardware
simulation. Outputs include JSON results, Markdown summaries, raw measurement
audits, QPY circuits, timing, provenance, and a validation bundle in `artifacts/`. The final stage generates an offline
HTML report, Markdown/JSON reports, CSV tables, SVG/PNG figures, and a verified
evidence manifest.
Each run must use a fresh output directory.

See [validation and reproducibility](docs/validation.md) for resource limits,
individual stages, evidence formats, and repeat runs.

## Test profiles and final report

```bash
# Faster integration profile; each run uses a fresh output folder
QCENN_PROFILE=smoke QCENN_ARTIFACTS_DIR=./artifacts/smoke \
  docker compose up --build --abort-on-container-exit --exit-code-from validation

# Independently check table metrics and evidence digests after a run
docker compose run --rm validation python -m qcenn_mi.evidence_report \
  --results /artifacts --verify-only
```

Open `artifacts/final-report.html` for checklist coverage, measured results,
plots, explicit limitations, and complete CSV downloads. The report separates
software validation, ideal numerical error, synthetic noisy quality, and
physical-device validation. See [publication evidence](docs/publication-evidence.md)
for experiment settings, claim mappings, historical discrepancies and releases.

The image preloads Aer’s actual wheel OpenMP library before starting Python,
which avoids the Linux `cannot allocate memory in static TLS block` startup
failure. Startup and real simulator execution are checked on AMD64 and ARM64 CI.

## Python installation

Use Python 3.11 or later; the locked validation environment targets Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

For development with supported dependency ranges, use
`python -m pip install -e ".[dev]"` instead of the locked installation.

Run a basic 2×2 quantum-cell example:

```bash
qcenn-mi --matrix 2.0 0.5 0.5 1.5 --shots 8192 --output-dir results/assumption-a1
```

Run individual campaigns:

```bash
# Compact coherent inverse action and circuit resources
python -m qcenn_mi.compact_benchmark --output-dir results/compact

# Complete inverse-action operator audit for 1000×1000 fixtures
python -m qcenn_mi.precision_benchmark --output-dir results/precision-1000

# Time-varying matrices, delayed updates, and acquisition error
python -m qcenn_mi.time_varying_benchmark --output-dir results/time-varying

# Native-gate and synthetic-noise checks; no physical QPU submission
python -m qcenn_mi.hardware --qubit-budget 42 --output-dir results/hardware

# New practical tracking, repeated noise controls, baselines and resource studies
python -m qcenn_mi.temporal_refresh_benchmark --config configs/full.json
python -m qcenn_mi.noise_verification_benchmark --config configs/full.json
python -m qcenn_mi.baseline_benchmark --config configs/full.json
python -m qcenn_mi.resource_benchmark --config configs/full.json

# Complete recurrent quantum circuits; no classical iterate reconstruction
python -m qcenn_mi.recurrent_quantum_benchmark --config configs/full.json \
  --output-dir results/recurrent-quantum

# Large recurrent states, logical noise, time-varying matrices and x1 figures
python -m qcenn_mi.recurrent_scaling_benchmark --config configs/full.json \
  --output-dir results/recurrent-scaling
```

For repeatable timings, set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and
`MKL_NUM_THREADS=1`. The complete validation runner applies these settings to
each stage automatically.

## Interpreting the results

The order-1000 precision study audits 13 real matrices, including SPD,
nonsymmetric, and indefinite inputs with controlled condition numbers up to
1000. Its polynomial target is `1e-12`, and the separate numerical acceptance
limit is `1e-10`. The archived worst operator residual is approximately
`7.3e-13`; see the [precision protocol and recorded results](docs/precision-1000.md).
These are ideal-simulation results for specified fixtures.

Amplitude encoding uses `ceil(log2(N))` data qubits, plus walk and selector
ancillas. The recorded order-1000 precision cases use 15–21 total qubits.
Dense classical eigendecomposition/SVD, circuit depth, postselection, and
measurement costs remain substantial. Worst-input postselection success falls
to approximately `1e-6` at condition number 1000.

Software validation and noisy-circuit quality are reported separately. The
existing 10×10 optimistic synthetic-noise case passes its quality gate, while
the 10×10 stress case and dense 100×100 optimistic case fail. A passing software
suite therefore does not establish hardware accuracy. Use
`--require-noisy-quality` with the hardware campaign to enforce its noisy gates.

The temporal method recompiles matrix snapshots. Its bounds require a positive
singular-value gap; acquisition error is distinct from quantum gate noise.
Finite-dimensional theory does not remove numerical, resource, or update-latency
limits. Rectangular, complex, singular, and numerically singular inputs are
outside the current coherent implementation's supported domain.

## Documentation

- [Validation, Docker, CI, and evidence formats](docs/validation.md)
- [Hybrid QCeNN experiments and physical-experiment protocol](docs/simulator-to-hardware.md)
- [Small coherent inverse-action construction](docs/coherent-inverse.md)
- [Large structured-statevector simulations](docs/coherent-large.md)
- [Compact circuits and hardware preparation](docs/compact-hardware.md)
- [Recurrent quantum convergence without classical iterate feedback](docs/recurrent-quantum.md)
- [Large recurrent/noisy/dynamical simulation and x1 diagnostics](docs/recurrent-scaling.md)
- [Matched dissipative baseline, changing spectra and condition-100 diagnosis](docs/dissipative-comparison.md)
- [1000×1000 precision and conditioning](docs/precision-1000.md)
- [Archived simulator results](https://github.com/vtavakkoli/QCeNN-MI/tree/main/results)

## Development

```bash
python -m ruff check src tests docker
python -m pytest -q
```

GitHub Actions runs AMD64/ARM64 startup checks, a smoke suite on pull requests,
and the complete Docker Compose suite on pushes to `main` and candidate tags. Each run uploads its evidence and validation bundle as a
workflow artifact and publishes the aggregate summary on the workflow run.

| Path | Purpose |
|---|---|
| `src/qcenn_mi/` | Solvers, quantum circuits, simulation campaigns, and validation runner |
| `tests/` | Numerical, circuit, tracking, and validation regression tests |
| `docs/` | Reproduction instructions and experiment protocols |
| `results/` | Selected archived simulator evidence |
| `.github/workflows/` | Continuous validation |

## Citation and license

**Citation and attribution are mandatory conditions of reuse under the
[QCeNN-MI Research Attribution and Citation License 1.0](LICENSE).**

Before first use in a project, add the following credit to its README,
NOTICE, or research documentation (for unmodified standalone evaluation,
keep the distributed `LICENSE` and `CITATION.cff` files):

> QCeNN-MI — Vahid Tavakkoli and Kabeh Mohsenzadegan (2026).
> https://github.com/vtavakkoli/QCeNN-MI

For scholarly papers, preprints, theses, presentations, technical reports,
public benchmarks, or other public research results using this project,
**cite the software** in the references or acknowledgments:

```bibtex
@software{tavakkoli_mohsenzadegan_qcenn_mi_2026,
  author  = {Vahid Tavakkoli and Kabeh Mohsenzadegan},
  title   = {QCeNN-MI: Quantum Cellular Nonlinear Network for Matrix Inversion},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/vtavakkoli/QCeNN-MI}
}
```

The GitHub **Cite this repository** feature draws its citation information
from [CITATION.cff](CITATION.cff). The hybrid dynamics are motivated by
Tavakkoli, Chedjou, and Kyamakya's
[2019 time-varying matrix-inversion solver](https://doi.org/10.3390/s19184002);
also cite that paper if its scientific contributions are used.

**This is the sole license for the current QCeNN-MI release.** It is a custom
source-available license, **not an OSI-approved open-source license**.
Academic and commercial reuse are permitted only subject to the
[attribution and citation requirements](LICENSE). No alternative license is
offered for the current release. Previously distributed copies remain subject
to the terms under which they were originally licensed.

## Polynomial recurrent-channel extension

See [polynomial recurrence](docs/polynomial-recurrent.md) for the explicit dense collision circuit, original/accelerated matched grids, dynamic/noise studies, resource limits and reproduction commands. The full validation profile includes this study. Per-update convergence gains are not claims of quantum runtime speedup.

The distinct [Chebyshev recurrent filter and cost study](docs/chebyshev-recurrent.md)
adds real-Julia quantum signal processing, signed filtering, finite phase error,
matched compiled circuits and an explicit readout/latency cost model. Its ideal
query separation is relative to the original recurrent channel; device timings
and an end-to-end quantum advantage remain unmeasured.

## MQSS Qiskit execution

Install with `python -m pip install -e '.[mqss]'`. Run `qcenn-mqss --size 2 --shots 1024 --output local.json` for a credential-free Aer rehearsal. For remote use, provide MQSS_TOKEN through your environment or secret manager. Keep job reports private if backend names or job IDs are sensitive.

1. Run `qcenn-mqss --list` to discover accessible online resources.
2. Select an authorized device and check the shot budget. Only `qcenn-mqss --submit RESOURCE --size 2 --shots 1024 --output measured.json` sends a job. Replace RESOURCE with its exact name. The provider may offer simulators too.
3. Save the job ID printed to stderr. A polling timeout leaves the job with the provider. Check its status before retrying.

This uses the compact inverse-action dense SPD fixture with a reference uncompute and measured ancillas. The JSON reports pre-routing depth, raw counts, acceptance, conditional echo return and intervals. The echo includes verification and readout errors. It cannot certify state fidelity or quantum advantage. MQSS performs final mapping. See the [adapter guide](https://munich-quantum-software-stack.github.io/MQSS-Interfaces/qiskit/user_guide/getting_started/).
