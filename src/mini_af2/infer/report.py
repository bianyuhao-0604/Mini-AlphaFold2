"""PDB writer (B-factor = pLDDT, 0-100 scale — design §7 global convention) + run fingerprint JSON."""
import hashlib
import json
import platform
from pathlib import Path

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU",
    "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE",
    "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL", "X": "UNK",
}


def write_pdb(path, coords_bb, plddt_0_100, seq_one_letter, residue_start=1):
    """coords_bb (L,4,3) backbone N,CA,C,O.  B-factor = pLDDT (NOT x100 — design §7.4).

    Columns follow the PDB ATOM record spec so downstream tools (PyMOL, Bio.PDB) can read it.
    """
    names = ["N", "CA", "C", "O"]
    lines, serial = [], 1
    for i in range(coords_bb.shape[0]):
        resname = ONE_TO_THREE.get(seq_one_letter[i].upper(), "UNK")
        for a, name in enumerate(names):
            x, y, z = coords_bb[i, a]
            atom_field = f" {name:<3s}" if len(name) < 4 else name
            lines.append(
                f"ATOM  {serial:5d} {atom_field} {resname:>3s} A{i + residue_start:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{plddt_0_100[i]:6.2f}          "
                f"{name[0]:>2s}")
            serial += 1
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


def low_confidence_segments(plddt, threshold=50.0):
    segs, start = [], None
    for i, p in enumerate(plddt):
        if p < threshold and start is None:
            start = i
        if p >= threshold and start is not None:
            segs.append((start, i - 1)); start = None
    if start is not None:
        segs.append((start, len(plddt) - 1))
    return segs


def fingerprint(model_tag, msa_db_version, mode, extra=None):
    payload = {"model": model_tag, "msa_db_version": msa_db_version, "retrieval_mode": mode,
               "platform": platform.platform(), "extra": extra or {}}
    payload["sha"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return payload
