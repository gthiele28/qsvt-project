# QSVT end to end: block-encoding a small Hamiltonian and running it in Qiskit

Code for a final project in CS 198-148 (Quantum Algorithms DeCal, UC Berkeley,
Fall 2026). It block-encodes H = XX + 0.5 ZI + 0.3 IZ with an LCU, finds QSP
phases with pyqsp, builds the QSVT circuit in Qiskit, and reproduces exp(-iHt)
on the Aer simulator.

Tested with Python 3.13 on macOS and Linux, using the pinned versions in
`requirements.txt`.

## Install

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Test (about 1 s, 13 tests)

    pytest -q

## Reproduce the figures and the table

Run from inside `experiments/`. Each script writes a CSV to `data/` and, for
figures, a PDF to `figures/`. Runtimes are from an Apple-silicon laptop.

| Script | Output | Runtime |
| --- | --- | --- |
| `fig1_qsp_response.py` | F1: QSP response for cos and sin, phase-finding vs truncation error | 1 s |
| `fig2_circuits.py` | F2: block-encoding and QSVT circuit diagrams | 1 s |
| `fig3_error_vs_degree.py` | F3: error vs polynomial degree | 7 s |
| `table1_resources.py` | T1: depth, CX count, postselection (10,000 shots) | 2 s |
| `fig4_alpha_study.py` | F4: degree and CX count vs subnormalization | 2 s |
| `fig5_threshold.py` | F5: smooth sign function of H | 13 s |
| `phase_timing.py` | wall-clock time of pyqsp phase finding | 2 s |

Seeds are fixed, so rerunning a script reproduces its CSV and PDF byte for byte
on the same machine; `data/phase_timing.csv` is the exception, since it records
wall-clock times. Another machine may differ in the last floating-point digits
of errors that sit at the ~1e-14 double-precision floor.

`find_phases` raises `PhaseFindingError` when a target exceeds 1 in magnitude on
[-1, 1] (no QSP phases exist) or when pyqsp's phases fail to reproduce the
polynomial; pyqsp alone only prints a warning and returns wrong phases. In F3
the three low-degree points where the truncated series exceeds 1 are marked
with an x and recorded with `error = nan`.

## Layout

    qsvt/hamiltonian.py      Pauli terms, alpha, exact references
    qsvt/qsp_phases.py       Jacobi-Anger coefficients, pyqsp phases, phase conversion
    qsvt/block_encoding.py   PREP, SELECT, U = PREP^dagger SELECT PREP
    qsvt/qsvt_circuit.py     projector phases, QSVT sequence, exp(-iHt) circuit
    qsvt/metrics.py          block extraction, error, success probability, gate counts
    tests/test_pipeline.py   one test group per pipeline stage, each checked against an exact reference
    experiments/             one script per figure or table
    data/  figures/          generated outputs, committed so every reported number traces to a file
