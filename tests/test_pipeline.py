"""Run with:  pytest -q   (about 1 s). One test group per pipeline stage, in build order."""
import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qsvt.block_encoding import block_encoding
from qsvt.hamiltonian import (TFIM_TERMS, alpha, exact_evolution, h_matrix,
                              matrix_function, with_identity_shift)
from qsvt.metrics import block, op_error, success_probability
from qsvt.qsp_phases import (SCALE, PhaseFindingError, eval_cheb, find_phases,
                             jacobi_anger_cos, jacobi_anger_sin, qsp_unitary_wx)
from qsvt.qsvt_circuit import hamiltonian_simulation_circuit, qsvt_circuit

N = 2
XS = np.linspace(-1, 1, 201)


def test_phase1_hamiltonian():
    H = h_matrix(TFIM_TERMS)
    assert np.allclose(H, H.conj().T)
    assert alpha(TFIM_TERMS) == pytest.approx(1.8)
    assert np.linalg.norm(H, 2) <= alpha(TFIM_TERMS)


@pytest.mark.parametrize("tau", [1.8, 3.6])
def test_phase2_jacobi_anger_series(tau):
    assert np.max(abs(eval_cheb(jacobi_anger_cos(tau, 24), XS) - SCALE * np.cos(tau * XS))) < 1e-10
    assert np.max(abs(eval_cheb(jacobi_anger_sin(tau, 25), XS) - SCALE * np.sin(tau * XS))) < 1e-10


@pytest.mark.parametrize("coefs", [jacobi_anger_cos(3.6, 14), jacobi_anger_sin(3.6, 15)])
def test_phase2_pyqsp_gives_imaginary_part(coefs):
    phis = find_phases(coefs)
    assert len(phis) == len(coefs) and np.allclose(phis, phis[::-1])
    got = np.array([qsp_unitary_wx(phis, a)[0, 0].imag for a in XS])
    assert np.max(abs(got - eval_cheb(coefs, XS))) < 1e-10


def test_phase2_invalid_target_raises():
    # scale 1 at degree 4 overshoots 1; pyqsp alone would return wrong phases silently
    with pytest.raises(PhaseFindingError):
        find_phases(jacobi_anger_cos(3.6, 4, scale=1.0))


@pytest.mark.parametrize("terms", [
    TFIM_TERMS,
    with_identity_shift(TFIM_TERMS, 2.0),
    [("XX", 1.0), ("ZI", -0.5), ("IZ", 0.3), ("YY", -0.7), ("II", 0.4)],
])
def test_phase3_block_encoding(terms):
    U = Operator(block_encoding(terms)).data
    assert op_error(U[:4, :4], h_matrix(terms) / alpha(terms)) < 1e-12
    assert np.allclose(U, U.conj().T)  # Hermitian, hence U = U^dagger


def test_phase3_controlled_block_encoding():
    M = Operator(block_encoding(TFIM_TERMS, controlled=True)).data
    U = Operator(block_encoding(TFIM_TERMS)).data
    assert np.allclose(M[:16, :16], np.eye(16)) and np.allclose(M[16:, 16:], U)


@pytest.mark.parametrize("kind", ["cos", "sin"])
def test_phase4_qsvt_block(kind):
    tau = alpha(TFIM_TERMS) * 1.0
    if kind == "cos":
        coefs, f = jacobi_anger_cos(tau, 12), lambda x: SCALE * np.cos(tau * x)
    else:
        coefs, f = jacobi_anger_sin(tau, 13), lambda x: SCALE * np.sin(tau * x)
    got = block(qsvt_circuit(TFIM_TERMS, coefs), N)
    assert op_error(got, matrix_function(TFIM_TERMS, f)) < 1e-10


def test_phase5_hamiltonian_simulation():
    t, d = 1.0, 14
    B = block(hamiltonian_simulation_circuit(TFIM_TERMS, t, d), N)
    assert op_error(B / (SCALE / 2), exact_evolution(TFIM_TERMS, t)) < 1e-10
    psi = np.array([1, 0, 0, 0], dtype=complex)
    assert success_probability(B, psi) == pytest.approx((SCALE / 2) ** 2, abs=1e-9)
