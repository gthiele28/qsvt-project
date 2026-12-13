"""Wall-clock time of pyqsp phase finding (sym_qsp) at the degrees used in the paper.
Times are machine-dependent, so the CSV records the platform that produced them."""
import platform
import time

import numpy as np
from common import write_csv

from qsvt.hamiltonian import TFIM_TERMS, alpha
from qsvt.qsp_phases import erf_sign_coefs, find_phases, jacobi_anger_cos, jacobi_anger_sin

REPEATS = 7
tau = alpha(TFIM_TERMS) * 2.0  # the headline run, t = 2
targets = [(f"cos, tau={tau:.1f}", d, jacobi_anger_cos(tau, d)) for d in (8, 14, 20, 30, 40)]
targets += [(f"sin, tau={tau:.1f}", d + 1, jacobi_anger_sin(tau, d + 1)) for d in (8, 14, 20, 30, 40)]
targets += [("erf, k=8", d, erf_sign_coefs(8, d)) for d in (69, 89)]

machine = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
rows = []
for name, d, coefs in targets:
    find_phases(coefs)  # validates the phases (and warms up the import) before timing
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        find_phases(coefs, check=False)
        times.append(time.perf_counter() - start)
    rows.append((name, d, f"{1e3 * np.median(times):.1f}", f"{1e3 * min(times):.1f}", machine))
write_csv("phase_timing.csv", ["target", "degree", "median_ms", "min_ms", "machine"], rows)
for r in rows:
    print(*r[:4], sep="  ")
