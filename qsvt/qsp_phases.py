"""Polynomial targets, pyqsp phase finding, and the 2x2 QSP reference."""
import contextlib
import io

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.special import jv

SCALE = 0.9  # every target is SCALE*f so that |poly| < 1 with margin


def jacobi_anger_cos(tau, d, scale=SCALE):
    """Chebyshev coefficients of scale*cos(tau*x), truncated at even degree d."""
    assert d % 2 == 0
    c = np.zeros(d + 1)
    c[0] = jv(0, tau)
    for k in range(1, d // 2 + 1):
        c[2 * k] = 2 * (-1) ** k * jv(2 * k, tau)
    return scale * c


def jacobi_anger_sin(tau, d, scale=SCALE):
    """Chebyshev coefficients of scale*sin(tau*x), truncated at odd degree d."""
    assert d % 2 == 1
    c = np.zeros(d + 1)
    for k in range((d - 1) // 2 + 1):
        c[2 * k + 1] = 2 * (-1) ** k * jv(2 * k + 1, tau)
    return scale * c


def truncation_bound(tau, d, kmax=400):
    """Sum of the dropped Jacobi-Anger coefficients, 2*sum_{k>d}|J_k(tau)|:
    an upper bound on max|truncated series - target| for cos and sin together."""
    k = np.arange(d + 1, kmax)
    return 2 * np.sum(np.abs(jv(k, tau)))


def find_phases(cheb_coefs, quiet=True):
    """pyqsp symmetric-QSP phases. Wx convention; the polynomial appears as
    Im<0|U|0>. Returns d+1 phases for a degree-d polynomial."""
    from pyqsp.angle_sequence import QuantumSignalProcessingPhases

    sink = io.StringIO() if quiet else None
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        phis, _reduced, _parity = QuantumSignalProcessingPhases(
            cheb_coefs, method="sym_qsp", chebyshev_basis=True)
    return np.asarray(phis, dtype=float)


def qsp_unitary_wx(phis, a):
    """2x2 reference: e^{i phi_0 Z} prod_k W(a) e^{i phi_k Z}, W an X-rotation."""
    s = np.sqrt(1 - a * a)
    W = np.array([[a, 1j * s], [1j * s, a]])
    rz = lambda p: np.diag([np.exp(1j * p), np.exp(-1j * p)])
    U = rz(phis[0])
    for p in phis[1:]:
        U = U @ W @ rz(p)
    return U


def to_qsvt_phases(phis):
    """Convert pyqsp Wx phases into projector-phase angles for a Hermitian block
    encoding, such that the |+>-postselected QSVT block equals Im P = the target.

    Wx -> reflection: W(a) = i e^{-i pi/4 Z} R(a) e^{-i pi/4 Z}, so interior phases
    shift by -pi/2 and the two ends by -pi/4. The leftover global factor (-i)^n is
    turned into the 'take the imaginary part' factor -i by adding (n-1)*pi/2 to
    the first phase."""
    phis = np.asarray(phis, dtype=float)
    n = len(phis) - 1
    out = phis - np.pi / 2
    out[0] += np.pi / 4
    out[-1] += np.pi / 4
    out[0] += (n - 1) * np.pi / 2
    return out


def eval_cheb(coefs, x):
    return cheb.chebval(x, coefs)


def erf_sign_coefs(k, d, scale=SCALE):
    """Chebyshev coefficients (odd degree d) of scale*erf(k*x), a smooth sign
    function whose transition has width ~ 2/k. Chebyshev interpolation; even
    coefficients are zeroed because the target is odd."""
    from scipy.special import erf
    assert d % 2 == 1
    c = cheb.Chebyshev.interpolate(lambda x: scale * erf(k * x), d).coef.copy()
    c[0::2] = 0.0
    return c
