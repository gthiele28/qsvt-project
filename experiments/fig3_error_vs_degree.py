"""F3: operator-norm error of the extracted block vs polynomial degree."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import FIGS, write_csv

from qsvt.hamiltonian import TFIM_TERMS, alpha, exact_evolution
from qsvt.metrics import block, op_error
from qsvt.qsp_phases import SCALE, truncation_bound
from qsvt.qsvt_circuit import hamiltonian_simulation_circuit

rows = []
for t in [1.0, 2.0, 4.0]:
    tau = alpha(TFIM_TERMS) * t
    for d in range(2, 42, 2):
        B = block(hamiltonian_simulation_circuit(TFIM_TERMS, t, d), 2)
        err = op_error(B / (SCALE / 2), exact_evolution(TFIM_TERMS, t))
        rows.append((t, tau, d, err, truncation_bound(tau, d)))
write_csv("fig3_error_vs_degree.csv", ["t", "tau", "d", "error", "bound"], rows)

fig, ax = plt.subplots(figsize=(5.2, 3.6))
for i, t in enumerate([1.0, 2.0, 4.0]):
    r = np.array([x for x in rows if x[0] == t])
    ax.semilogy(r[:, 2], r[:, 3], "o-", ms=3, color=f"C{i}", label=rf"$\tau=\alpha t={r[0, 1]:.1f}$")
    ax.semilogy(r[:, 2], r[:, 4], "--", lw=0.8, color=f"C{i}")
    ax.axvline(np.e * r[0, 1] / 2, color=f"C{i}", lw=0.5, ls=":")
ax.set_ylim(1e-16, 10)
ax.set_xlabel("cosine degree d (sine uses d + 1)")
ax.set_ylabel(r"$\| \mathrm{block}/(s/2) - e^{-iHt} \|$")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "fig3_error_vs_degree.pdf")
