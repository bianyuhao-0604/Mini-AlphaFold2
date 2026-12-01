#!/usr/bin/env bash
# M1: build the MMseqs2 DB from the global canonical sequence library, plus the
# aligned-mode search DBs (UniRef90/MGnify/SmallBFD).  MMseqs2 is an external binary.
set -euo pipefail
SEQ_LIB=${1:-data_cache/seq_lib/seqs.fasta}
OUT=${2:-data_cache/seq_lib}
mmseqs createdb "$SEQ_LIB" "$OUT/seqsDB"
mmseqs linclust "$OUT/seqsDB" "$OUT/cluDB" tmp --min-seq-id 0.3 -c 0.7 --cov-mode 2
echo "linclust done; per-design cost estimate 0.5-1.5 CPU-days (M1 re-measure)"
