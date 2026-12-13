"""F4: adding c*I to H changes no physics but inflates alpha, the degree and the depth."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import FIGS, write_csv

from qsvt.hamiltonian import TFIM_TERMS, alpha, exact_evolution, with_identity_shift
from qsvt.metrics import block, op_error, resources
from qsvt.qsp_phases import SCALE, PhaseFindingError
from qsvt.qsvt_circuit import hamiltonian_simulation_circuit

t, eps = 1.0, 1e-6
rows = []
for c in [0.0, 1.0, 2.0, 4.0, 6.0]:
    terms = with_identity_shift(TFIM_TERMS, c)
    for d in range(2, 80, 2):
        try:
            qc = hamiltonian_simulation_circuit(terms, t, d)
        except PhaseFindingError:
            continue  # truncated target exceeds 1 at this low degree; cannot meet eps anyway
        err = op_error(block(qc, 2) / (SCALE / 2), exact_evolution(terms, t))
        if err < eps:
            res = resources(qc)
            rows.append((c, alpha(terms), d, err, res["depth"], res["cx"]))
            break
write_csv("fig4_alpha_study.csv", ["c", "alpha", "d", "error", "depth", "cx"], rows)

r = np.array(rows)
slope, icpt = np.polyfit(r[:, 1], r[:, 2], 1)
print(f"fit: d = {slope:.2f} * alpha + {icpt:.2f};  e*t/2 = {np.e * t / 2:.2f}")
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(r[:, 1], r[:, 2], "o-", label="smallest d with error < 1e-6")
ax.plot(r[:, 1], np.e * t / 2 * r[:, 1], "k--", lw=0.8, label=r"$e\,\alpha t/2$")
ax.set_xlabel(r"subnormalization $\alpha$ (t = 1)")
ax.set_ylabel("degree d")
ax2 = ax.twinx()
ax2.plot(r[:, 1], r[:, 5], "s:", color="C1")
ax2.set_ylabel("CX count", color="C1")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGS / "fig4_alpha_study.pdf")
