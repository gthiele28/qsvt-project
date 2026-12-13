"""Exact block extraction, error and success probability, plus resource counts."""
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Operator

BASIS = ["rz", "sx", "x", "cx"]


def block(qc, n):
    """Top-left 2^n x 2^n block: every non-system qubit projected on |0>.
    Valid because the system occupies the lowest-index qubits."""
    return Operator(qc).data[: 2 ** n, : 2 ** n]


def op_error(A, B):
    return float(np.linalg.norm(A - B, 2))


def success_probability(blk, psi):
    """Probability that all ancillas read 0 when the system starts in psi."""
    return float(np.linalg.norm(blk @ psi) ** 2)


def resources(qc):
    tq = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=7)
    ops = tq.count_ops()
    return {"qubits": qc.num_qubits, "depth": tq.depth(), "cx": int(ops.get("cx", 0))}
