"""Polynomial targets, pyqsp phase finding, and the 2x2 QSP reference."""
import contextlib
import io

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.special import jv

SCALE = 0.9  # every target is SCALE*f so that |poly| < 1 with margin
CHECK_TOL = 1e-9  # largest |Im P - poly| on the check grid before phases count as wrong


class PhaseFindingError(ValueError):
    """The target is not a valid QSP polynomial, or the phases do not reproduce it.
    pyqsp itself only prints "Max iteration reached" and returns wrong phases."""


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


def max_abs(cheb_coefs, n=4001):
    """max |poly(x)| over a uniform grid on [-1, 1]."""
    return float(np.max(np.abs(eval_cheb(cheb_coefs, np.linspace(-1, 1, n)))))


def find_phases(cheb_coefs, quiet=True, check=True):
    """pyqsp symmetric-QSP phases. Wx convention; the polynomial appears as
    Im<0|U|0>. Returns d+1 phases for a degree-d polynomial.

    With check=True, raises PhaseFindingError if max|poly| >= 1 on [-1, 1] (no
    valid phases exist) or if the returned phases miss the polynomial by more
    than CHECK_TOL on a grid, instead of returning wrong phases silently."""
    from pyqsp.angle_sequence import QuantumSignalProcessingPhases

    if check and (peak := max_abs(cheb_coefs)) >= 1:
        raise PhaseFindingError(f"max|poly| = {peak:.4f} >= 1 on [-1, 1]; not a valid QSP target")
    sink = io.StringIO() if quiet else None
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        phis, _reduced, _parity = QuantumSignalProcessingPhases(
            cheb_coefs, method="sym_qsp", chebyshev_basis=True)
    phis = np.asarray(phis, dtype=float)
    if check:
        xs = np.linspace(-1, 1, 41)
        miss = max(abs(qsp_unitary_wx(phis, a)[0, 0].imag - eval_cheb(cheb_coefs, a)) for a in xs)
        if miss > CHECK_TOL:
            raise PhaseFindingError(f"phases reproduce the polynomial only to {miss:.1e}")
    return phis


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
