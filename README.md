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

## Test (about 1 s, 12 tests)

    pytest -q

## Reproduce the figures and the table

Run from inside `experiments/`. Each script writes a CSV to `data/` and, for
figures, a PDF to `figures/`.

| Script | Output | Runtime |
| --- | --- | --- |
| `fig1_qsp_response.py` | F1: QSP response for cos and sin | 1 s |
| `fig2_circuits.py` | F2: block-encoding and QSVT circuit diagrams | a few s |
| `fig3_error_vs_degree.py` | F3: error vs polynomial degree | 13 s |
| `table1_resources.py` | T1: depth, CX count, postselection (10,000 shots) | 3 s |
| `fig4_alpha_study.py` | F4: degree and CX count vs subnormalization | 4 s |
| `fig5_threshold.py` | F5 (optional): smooth sign function of H | 24 s |

## Layout

    qsvt/hamiltonian.py      Pauli terms, alpha, exact references
    qsvt/qsp_phases.py       Jacobi-Anger coefficients, pyqsp phases, phase conversion
    qsvt/block_encoding.py   PREP, SELECT, U = PREP^dagger SELECT PREP
    qsvt/qsvt_circuit.py     projector phases, QSVT sequence, exp(-iHt) circuit
    qsvt/metrics.py          block extraction, error, success probability, gate counts
    tests/test_pipeline.py   one test group per pipeline stage, each checked against an exact reference
    experiments/             one script per figure or table
    data/  figures/          generated outputs, committed so every reported number traces to a file
