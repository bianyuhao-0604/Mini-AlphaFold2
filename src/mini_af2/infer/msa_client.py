"""Three retrieval modes (design §7): aligned (default, MMseqs2 x UniRef90/MGnify/SmallBFD),
demo (ColabFold API behind --demo), strict (jackhmmer/HHblits x full BFD).

Each backend returns an a3m string + db-version fingerprint; the caller records provenance.
Local MMseqs2 backends shell out to prebuilt pipelines (scripts/build_mmseqs_dbs.sh).
"""
import json
import subprocess
from pathlib import Path

DEMO_NOTE = "demo mode: UniRef30+metagenomic (ColabFold API) — NOT training-consistent; main-table excluded"


def read_query_fasta(path):
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise ValueError("expected one FASTA record")
    sequence = "".join(lines[1:]).upper()
    if not sequence or not sequence.isascii() or not sequence.isalpha():
        raise ValueError("FASTA query must be a nonempty ungapped protein sequence")
    return sequence


def aligned_mmseqs2(fasta_path, db_cfg, out_dir, threads=8, max_hits=5000):
    """Local MMseqs2 easy-search -> a3m reconstruction (approximate; strict parity needs jackhmmer)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    hits = out / "hits.tsv"; prof = out / "profile"
    cmd = ["mmseqs", "easy-search", str(fasta_path), db_cfg["target_db"], str(hits), str(prof),
           "--threads", str(threads), "--max-seqs", str(max_hits), "-a", "--format-output",
           "target,qstart,qend,tstart,tend,qaln,taln"]
    subprocess.run(cmd, check=True)
    query = read_query_fasta(fasta_path)
    return _a3m_from_hits(hits.read_text().splitlines(), query, max_hits), db_cfg.get("version", "unrecorded")


def demo_colabfold(fasta_path, out_dir, host="https://api.colabfold.com"):
    import urllib.request
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(f"{host}/ticket/msa", data=json.dumps({
        "fasta_text": Path(fasta_path).read_text()}).encode()).read()
    return DEMO_NOTE + "\n" + data.decode(), "colabfold-api"


def strict_jackhmmer(fasta_path, db_cfg, out_dir, threads=8):
    """Reference pipeline: jackhmmer (UniRef90/MGnify) + hhblits (BFD) — full parity path."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    a3m_parts = []
    for name, tool, db in db_cfg["dbs"]:
        sto = out / f"{name}.sto"
        if tool == "jackhmmer":
            subprocess.run(["jackhmmer", "-N", "3", "-o", str(out / f"{name}.log"),
                            "--cpu", str(threads), "-A", str(sto), str(fasta_path), db], check=True)
        else:
            subprocess.run(["hhblits", "-o", str(out / f"{name}.hhr"), "-oa3m", str(out / f"{name}.a3m"),
                            "-cpu", str(threads), "-n", "3", "-d", db, "-i", str(fasta_path)], check=True)
            a3m_parts.append((name, (out / f"{name}.a3m").read_text()))
            continue
        a3m_parts.append((name, _sto_to_a3m(sto.read_text())))
    merged = []
    for name, text in a3m_parts:
        for line in text.splitlines():
            if line.startswith(">") or line.strip():
                merged.append(line)
    return "\n".join(merged), db_cfg.get("version", "unrecorded")


def _a3m_from_hits(lines, query, max_hits=5000):
    """Project each gapped hit onto the full FASTA query."""
    out = [">query", query]
    for line in lines[:max_hits]:
        target, start, end, _, _, qaln, taln = line.split("\t")
        start, end = int(start), int(end)
        if (not 1 <= start <= end <= len(query) or len(qaln) != len(taln)
                or qaln.replace("-", "").upper() != query[start - 1:end]):
            raise ValueError(f"invalid query alignment for MMseqs hit {target}")
        out.extend((f">{target}", "-" * (start - 1) + _a3m_row(qaln, taln) + "-" * (len(query) - end)))
    return "\n".join(out)


def _a3m_row(query_aln, target_aln):
    if len(query_aln) != len(target_aln):
        raise ValueError("alignment rows have different lengths")
    parts = []
    for query, target in zip(query_aln, target_aln):
        target = "-" if target == "." else target
        if query not in ".-":
            parts.append(target.upper())
        elif target != "-":
            parts.append(target.lower())
    return "".join(parts)


def _sto_to_a3m(sto_text):
    seqs = {}
    for line in sto_text.splitlines():
        if line.startswith("#"):
            continue
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("//"):
            name, seq = parts[0], parts[1]
            seqs.setdefault(name, []).append(seq)
    if not seqs:
        raise ValueError("Stockholm alignment has no sequence rows")
    query_name = next(iter(seqs))
    query = "".join(seqs.pop(query_name))
    out = [">query", query.replace(".", "").replace("-", "").upper()]
    for name, chunks in seqs.items():
        out.extend((f">{name}", _a3m_row(query, "".join(chunks))))
    return "\n".join(out)
