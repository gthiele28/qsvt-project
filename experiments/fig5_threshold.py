"""F5 (stretch): a smooth sign function of H/alpha through the same QSVT circuit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import FIGS, write_csv
from scipy.special import erfc

from qsvt.hamiltonian import TFIM_TERMS, alpha, h_matrix, matrix_function
from qsvt.metrics import block, op_error
from qsvt.qsp_phases import SCALE, erf_sign_coefs, eval_cheb
from qsvt.qsvt_circuit import qsvt_circuit

gap = np.min(np.abs(np.linalg.eigvalsh(h_matrix(TFIM_TERMS)))) / alpha(TFIM_TERMS)
xs = np.linspace(-1, 1, 4001)
sign_ref = matrix_function(TFIM_TERMS, np.sign)
rows = []
for k in [2, 4, 8]:
    for d in range(5, 91, 4):
        coefs = erf_sign_coefs(k, d)
        if np.max(np.abs(eval_cheb(coefs, xs))) >= 0.99:
            continue  # not a valid QSP target at this degree
        B = block(qsvt_circuit(TFIM_TERMS, coefs), 2)
        rows.append((k, d, op_error(B / SCALE, sign_ref), erfc(k * gap)))
write_csv("fig5_threshold.csv", ["k", "d", "error", "erfc_k_gap"], rows)

fig, ax = plt.subplots(figsize=(5.2, 3.6))
for i, k in enumerate([2, 4, 8]):
    r = np.array([x for x in rows if x[0] == k])
    ax.semilogy(r[:, 1], r[:, 2], "o-", ms=3, color=f"C{i}", label=f"k = {k}")
    ax.axhline(r[0, 3], color=f"C{i}", lw=0.8, ls="--")
ax.set_xlabel("polynomial degree d")
ax.set_ylabel(r"$\| \mathrm{block}/s - \mathrm{sign}(H) \|$")
ax.legend(frameon=False, title=f"gap of H/α = {gap:.3f}")
fig.tight_layout()
fig.savefig(FIGS / "fig5_threshold.pdf")
