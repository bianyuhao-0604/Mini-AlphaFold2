"""Residue encodings and geometry constants for mini-af2."""
from ._openfold_tables import ATOM37, CHI_ATOMS

# Keep the residue and MSA encodings stable for existing NPZ files and model weights.
AA20 = "ACDEFGHIKLMNPQRSTVWY"
RESTYPES = AA20 + "X"                      # 21 residue types (AF2 restype order: 20 aa + X)
RESIDX = {c: i for i, c in enumerate(RESTYPES)}
# a3m/one-hot alphabet: 20 aa + X + gap(-) = 22 classes (masked-MSA output classes)
MSA_ALPHABET = AA20 + "X-"
MSA_CLS = {c: i for i, c in enumerate(MSA_ALPHABET)}
BB4_NAMES = ("N", "CA", "C", "O")
BACKBONE_IDX = {name: ATOM37.index(name) for name in BB4_NAMES}
CB_IDX = ATOM37.index("CB")
N_CHI = {k: sum(1 for t in v if t) for k, v in CHI_ATOMS.items()}
# ideal geometry for the backbone-only violation loss (parity-gated)
IDEAL_CN_BOND = 1.329            # Angstrom (peptide C-N)
IDEAL_CACN_ANGLE = 2.124         # rad (CA-C-N)
IDEAL_CNCA_ANGLE = 1.941         # rad (C-N-CA)
CLASH_MIN_DIST = 3.4             # backbone CA clash guard (registered simplification)

# distogram / pLDDT bins (parity-gated exact edges)
DISTOGRAM_BINS = 64
DISTOGRAM_MIN = 2.3125
DISTOGRAM_MAX = 21.6875
PLDDT_BINS = 50                  # 0-100 equal-width, bin width 2
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
LDDT_RADIUS = 15.0


def distogram_bin(dist):
    """Map an Angstrom distance to its distogram bin (pure python; used by tests + losses)."""
    x = min(max(dist, DISTOGRAM_MIN), DISTOGRAM_MAX)
    b = int((x - DISTOGRAM_MIN) / (DISTOGRAM_MAX - DISTOGRAM_MIN) * DISTOGRAM_BINS)
    return min(b, DISTOGRAM_BINS - 1)


def plddt_bin(conf_0_100):
    b = int(conf_0_100 / 100.0 * PLDDT_BINS)
    return min(max(b, 0), PLDDT_BINS - 1)
