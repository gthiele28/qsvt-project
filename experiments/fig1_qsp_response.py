"""F1: target vs achieved QSP response for cos and sin, with the error on a log axis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import FIGS, write_csv

from qsvt.hamiltonian import TFIM_TERMS, alpha
from qsvt.qsp_phases import (SCALE, find_phases, jacobi_anger_cos, jacobi_anger_sin,
                             qsp_unitary_wx)

t, d = 2.0, 14
tau = alpha(TFIM_TERMS) * t
xs = np.linspace(-1, 1, 401)
rows = []
fig, (ax, axe) = plt.subplots(2, 1, figsize=(5.2, 4.6), sharex=True, height_ratios=[2, 1])
for name, coefs, f in [("cos", jacobi_anger_cos(tau, d), np.cos), ("sin", jacobi_anger_sin(tau, d + 1), np.sin)]:
    phis = find_phases(coefs)
    got = np.array([qsp_unitary_wx(phis, a)[0, 0].imag for a in xs])
    target = SCALE * f(tau * xs)
    ax.plot(xs, target, "k--", lw=0.8)
    ax.plot(xs, got, label=f"{name}, degree {len(phis) - 1}")
    axe.semilogy(xs, np.abs(got - target) + 1e-17, label=name)
    rows += [(name, x, g, tg) for x, g, tg in zip(xs, got, target)]
ax.set_ylabel(r"Im$\langle 0|U_\Phi|0\rangle$")
ax.legend(frameon=False)
axe.set_xlabel("x (an eigenvalue of H/α)")
axe.set_ylabel("|error|")
fig.tight_layout()
fig.savefig(FIGS / "fig1_qsp_response.pdf")
write_csv("fig1_qsp_response.csv", ["function", "x", "achieved", "target"], rows)
