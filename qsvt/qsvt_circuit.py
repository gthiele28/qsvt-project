"""QSVT of a Hermitian block encoding with one signal qubit.

Register layout (little-endian):
    0 .. n-1        system
    n .. n+m-1      PREP ancillas
    n+m             signal qubit (projector-controlled phases; |+> picks the real part)
    n+m+1           LCU qubit (only in hamiltonian_simulation_circuit)
"""
import numpy as np
from qiskit import QuantumCircuit

from .block_encoding import block_encoding, num_prep_qubits
from .qsp_phases import (SCALE, find_phases, jacobi_anger_cos, jacobi_anger_sin,
                         to_qsvt_phases)


def _layout(terms):
    n, m = len(terms[0][0]), num_prep_qubits(terms)
    return n, m, list(range(n, n + m)), n + m


def _cpi_not(qc, anc, signal):
    """Flip the signal qubit iff all PREP ancillas are |0> (open controls)."""
    qc.mcx(anc, signal, ctrl_state=0)


def projector_phase(qc, anc, signal, phi, phi_alt=None, lcu=None):
    """exp(+i phi (2 Pi - I)) if signal = |0>, exp(-i phi (2 Pi - I)) if |1>.
    With lcu given, the angle is phi when the LCU qubit is |0> and phi_alt when |1>
    (phi=None means: identity when the LCU qubit is |0>)."""
    _cpi_not(qc, anc, signal)
    if phi is not None:
        qc.rz(2 * phi, signal)
    if lcu is not None:
        qc.crz(2 * (phi_alt - (phi or 0.0)), lcu, signal)
    _cpi_not(qc, anc, signal)


def qsvt_circuit(terms, cheb_coefs):
    """Circuit on n + m + 1 qubits. With PREP ancillas and signal projected on |0>,
    its block is poly(H / alpha), poly being the real Chebyshev series given."""
    n, m, anc, sig = _layout(terms)
    psis = to_qsvt_phases(find_phases(cheb_coefs))
    U = block_encoding(terms).to_gate(label="U_H")
    qc = QuantumCircuit(n + m + 1)
    qc.h(sig)
    # operator product  G(psi_0) U G(psi_1) U ... U G(psi_d)  ->  apply right to left
    for k in range(len(psis) - 1, -1, -1):
        projector_phase(qc, anc, sig, psis[k])
        if k > 0:
            qc.append(U, range(n + m))
    qc.h(sig)
    return qc


def hamiltonian_simulation_circuit(terms, t, d, scale=SCALE):
    """Circuit on n + m + 2 qubits whose all-ancilla-|0> block is
    (scale / 2) * exp(-i H t), up to the polynomial truncation error.

    cos(Ht) uses even degree d, sin(Ht) uses odd degree d + 1. The two QSVT
    sequences share every gate except the rotation angles, so the LCU qubit only
    controls (i) an angle difference per phase and (ii) the one extra U and phase
    of the longer sin sequence."""
    assert d % 2 == 0, "d is the (even) cosine degree; sine uses d + 1"
    from .hamiltonian import alpha

    n, m, anc, sig = _layout(terms)
    lcu = sig + 1
    tau = alpha(terms) * t
    pc = to_qsvt_phases(find_phases(jacobi_anger_cos(tau, d, scale)))      # d + 1 angles
    ps = to_qsvt_phases(find_phases(jacobi_anger_sin(tau, d + 1, scale)))  # d + 2 angles
    U = block_encoding(terms).to_gate(label="U_H")
    cU = block_encoding(terms, controlled=True).to_gate(label="cU_H")

    qc = QuantumCircuit(n + m + 2)
    qc.h(lcu)
    qc.sdg(lcu)          # weight -i on the sin branch
    qc.h(sig)
    # time order = operator product read right to left.
    # sin only (LCU = 1): its last phase and one extra U
    projector_phase(qc, anc, sig, None, ps[d + 1], lcu)
    qc.append(cU, list(range(n + m)) + [lcu])
    # shared part: cos phase k rides with sin phase k
    for k in range(d, -1, -1):
        projector_phase(qc, anc, sig, pc[k], ps[k], lcu)
        if k > 0:
            qc.append(U, range(n + m))
    qc.h(sig)
    qc.h(lcu)
    return qc
