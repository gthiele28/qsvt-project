"""F1: target vs achieved QSP response for cos and sin. The lower panel separates
the two error sources: achieved vs the degree-d polynomial (phase finding, ~1e-15)
and achieved vs the target function s*f(tau x) (Jacobi-Anger truncation)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import FIGS, write_csv
from matplotlib.lines import Line2D

from qsvt.hamiltonian import TFIM_TERMS, alpha
from qsvt.qsp_phases import (SCALE, eval_cheb, find_phases, jacobi_anger_cos, jacobi_anger_sin,
                             qsp_unitary_wx)

t, d = 2.0, 14
tau = alpha(TFIM_TERMS) * t
xs = np.linspace(-1, 1, 401)
rows = []
fig, (ax, axe) = plt.subplots(2, 1, figsize=(5.2, 5.0), sharex=True, height_ratios=[2, 1.4])
for i, (name, coefs, f) in enumerate([("cos", jacobi_anger_cos(tau, d), np.cos),
                                      ("sin", jacobi_anger_sin(tau, d + 1), np.sin)]):
    phis = find_phases(coefs)
    got = np.array([qsp_unitary_wx(phis, a)[0, 0].imag for a in xs])
    poly = eval_cheb(coefs, xs)
    target = SCALE * f(tau * xs)
    ax.plot(xs, got, color=f"C{i}", label=f"{name}, degree {len(phis) - 1}")
    ax.plot(xs, target, "k--", lw=0.8, label=r"target $s f(\tau x)$" if i == 0 else None)
    axe.semilogy(xs, np.abs(got - target) + 1e-17, color=f"C{i}")
    axe.semilogy(xs, np.abs(got - poly) + 1e-17, color=f"C{i}", lw=0.6, alpha=0.6)
    rows += [(name, x, g, p, tg) for x, g, p, tg in zip(xs, got, poly, target)]
ax.set_ylabel(r"Im$\langle 0|U_\Phi|0\rangle$")
h, l = ax.get_legend_handles_labels()  # order: cos, target, sin -> cos, sin, target
ax.legend([h[0], h[2], h[1]], [l[0], l[2], l[1]], frameon=False, loc="upper left", fontsize=8)
axe.legend(handles=[Line2D([], [], color="0.3", label="vs target (truncation)"),
                    Line2D([], [], color="0.3", lw=0.6, alpha=0.6, label="vs polynomial (phase finding)")],
           frameon=False, fontsize=8, loc="upper center", ncol=2)
axe.set_ylim(1e-18, 1e-6)
axe.set_xlabel("x (an eigenvalue of H/α)")
axe.set_ylabel("|error|")
fig.tight_layout()
fig.savefig(FIGS / "fig1_qsp_response.pdf")
write_csv("fig1_qsp_response.csv", ["function", "x", "achieved", "polynomial", "target"], rows)
