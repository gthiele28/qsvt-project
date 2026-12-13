"""LCU block encoding U = PREP^dagger . SELECT . PREP of H / alpha.

Register layout inside every circuit in this project (little-endian):
    qubits 0 .. n-1      system
    qubits n .. n+m-1    PREP ancillas (m = ceil(log2 L))
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliGate, StatePreparation


def num_prep_qubits(terms):
    return max(1, int(np.ceil(np.log2(len(terms)))))


def prep_gate(terms):
    """Unitary whose first column is sqrt(|c_j| / alpha) (zero-padded)."""
    m = num_prep_qubits(terms)
    w = np.zeros(2 ** m)
    w[: len(terms)] = [abs(c) for _, c in terms]
    return StatePreparation(np.sqrt(w / w.sum()), label="PREP")


def select_circuit(terms, extra_control=False):
    """SELECT = sum_j |j><j| (x) sign(c_j) P_j. With extra_control=True one more
    control qubit is appended after the PREP ancillas (used by the LCU of cos and
    sin, which needs a controlled block encoding)."""
    n, m = len(terms[0][0]), num_prep_qubits(terms)
    qc = QuantumCircuit(n + m + (1 if extra_control else 0), name="SELECT")
    controls = list(range(n, n + m)) + ([n + m] if extra_control else [])
    for j, (label, c) in enumerate(terms):
        if set(label) == {"I"} and c > 0:
            continue  # controlled identity is the identity
        term = QuantumCircuit(n, global_phase=0.0 if c > 0 else np.pi)
        term.append(PauliGate(label), range(n))
        state = j + ((1 << m) if extra_control else 0)  # ancillas == j (and control == 1)
        gate = term.to_gate(label=label).control(len(controls), ctrl_state=state)
        qc.append(gate, controls + list(range(n)))
    return qc


def block_encoding(terms, controlled=False):
    """Circuit on n + m qubits (+1 control if controlled=True) whose ancilla-|0>
    block is H / alpha. Only SELECT needs the control: PREP^dagger PREP = I."""
    n, m = len(terms[0][0]), num_prep_qubits(terms)
    qc = QuantumCircuit(n + m + (1 if controlled else 0), name="cU_H" if controlled else "U_H")
    anc = list(range(n, n + m))
    prep = prep_gate(terms)
    qc.append(prep, anc)
    qc.compose(select_circuit(terms, extra_control=controlled), inplace=True)
    qc.append(prep.inverse(), anc)
    return qc
