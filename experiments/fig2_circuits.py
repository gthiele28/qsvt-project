import matplotlib
matplotlib.use("Agg")
from common import FIGS

from qsvt.block_encoding import block_encoding
from qsvt.hamiltonian import TFIM_TERMS
from qsvt.qsp_phases import jacobi_anger_cos
from qsvt.qsvt_circuit import qsvt_circuit

qsvt_circuit(TFIM_TERMS, jacobi_anger_cos(1.8, 2)).draw("mpl", fold=-1).savefig(
    FIGS / "fig2_qsvt_sequence.pdf", bbox_inches="tight")
block_encoding(TFIM_TERMS).draw("mpl").savefig(
    FIGS / "fig2_block_encoding.pdf", bbox_inches="tight")
