"""T1: resources and postselection for t = 2: exact probability vs 10,000 Aer shots."""
import numpy as np
from common import write_csv
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import random_statevector
from qiskit_aer import AerSimulator

from qsvt.hamiltonian import TFIM_TERMS, exact_evolution
from qsvt.metrics import block, op_error, resources, success_probability
from qsvt.qsp_phases import SCALE
from qsvt.qsvt_circuit import hamiltonian_simulation_circuit

t, shots, n = 2.0, 10_000, 2
sim = AerSimulator()
states = {
    "|00>": np.array([1, 0, 0, 0], dtype=complex),
    "uniform": np.ones(4, dtype=complex) / 2,
    "random (seed 7)": random_statevector(4, seed=7).data,
}
rows = []
run = 0
for d in [8, 14, 20]:
    core = hamiltonian_simulation_circuit(TFIM_TERMS, t, d)
    B = block(core, n)
    err = op_error(B / (SCALE / 2), exact_evolution(TFIM_TERMS, t))
    res = resources(core)
    n_anc = core.num_qubits - n
    for name, psi in states.items():
        qc = QuantumCircuit(core.num_qubits, n_anc)
        qc.initialize(psi, range(n))
        qc.compose(core, inplace=True)
        qc.measure(range(n, core.num_qubits), range(n_anc))
        run += 1
        counts = sim.run(transpile(qc, sim), shots=shots, seed_simulator=1000 + run).result().get_counts()
        p_hat = counts.get("0" * n_anc, 0) / shots
        sigma = np.sqrt(p_hat * (1 - p_hat) / shots)
        rows.append((d, res["qubits"], res["depth"], res["cx"], f"{err:.2e}", name,
                     f"{success_probability(B, psi):.4f}", f"{p_hat:.4f}", f"{sigma:.4f}"))
write_csv("table1_resources.csv",
          ["d", "qubits", "depth", "cx", "error", "state", "p_exact", "p_shots", "sigma"], rows)
for r in rows:
    print(*r, sep="  ")
