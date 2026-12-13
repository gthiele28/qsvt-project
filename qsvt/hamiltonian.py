"""The Hamiltonian, its LCU data, and exact references. Everything uses Qiskit's
little-endian Pauli labels (rightmost character acts on qubit 0)."""
import numpy as np
from scipy.linalg import expm
from qiskit.quantum_info import SparsePauliOp

# H = XX + 0.5*ZI + 0.3*IZ  (two-site transverse-field Ising model)
TFIM_TERMS = [("XX", 1.0), ("ZI", 0.5), ("IZ", 0.3)]


def with_identity_shift(terms, c):
    """Add c*I to H. Physically a global phase; it inflates alpha by c."""
    n = len(terms[0][0])
    return list(terms) + ([("I" * n, float(c))] if c != 0 else [])


def alpha(terms):
    """LCU subnormalization: sum of |coefficients|."""
    return float(sum(abs(c) for _, c in terms))


def h_matrix(terms):
    return SparsePauliOp.from_list(terms).to_matrix()


def exact_evolution(terms, t):
    return expm(-1j * t * h_matrix(terms))


def matrix_function(terms, f):
    """f applied to the eigenvalues of H/alpha (the reference for any QSVT block)."""
    evals, evecs = np.linalg.eigh(h_matrix(terms) / alpha(terms))
    return (evecs * f(evals)) @ evecs.conj().T
