#!/usr/bin/env python3
"""Shred genomes into overlapping windows and write canonical k-mer counts for fastsne.

    shred_tnf.py --len 2000 --step 200 [--k 4] [--linear] genome1.fna[.gz] [genome2 ...] > shreds.tsv
    shred_tnf.py --len 5000 --cov 30 [--sd 0.5] [--error 0.03] [--seed 1] genomes... > reads.tsv

Each sequence (every record of every file) is cut into windows of --len bp starting every --step bp. Sequences are
taken as circular unless --linear, so windows wrap the origin and a closed genome gives len/step windows over
every position. Output rows: id<TAB>counts, id = genome|record|start (genome = the file name up to
"_genomic" or the first dot), counts = canonical k-mer counts (136 dims for k 4, 512 for k 5; a k-mer and its
reverse complement are one feature), with a header line. A window counts the k-mers that start inside it.
k-mers with a base other than ACGT are skipped.

--cov C simulates reads instead: random start positions (C x sequence length / median length reads per
sequence), log-normal lengths with median --len and log-sd --sd (capped at the sequence length), random strand
(irrelevant for canonical counts) and substitutions at rate --error. Ids are genome|record|start|length.
"""
import argparse
import gzip
import os
import sys
from math import gcd

import numpy as np


def read_fasta(fn):
    op = gzip.open if fn.endswith(".gz") else open
    name, seq = None, []
    with op(fn, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:].split()[0], []
            else:
                seq.append(line.strip())
    if name is not None:
        yield name, "".join(seq)


def canonical_map(k):
    """column of each of the 4^k k-mer codes (A0 C1 G2 T3, first base most significant) among the canonical ones"""
    n = 4 ** k
    codes = np.arange(n)
    rc = np.zeros(n, dtype=np.int64)
    for i in range(k):   # base i from the left of the k-mer becomes base i from the right, complemented
        b = (codes >> (2 * (k - 1 - i))) & 3
        rc |= (3 - b) << (2 * i)
    canon = np.minimum(codes, rc)
    uniq, col = np.unique(canon, return_inverse=True)
    return col, len(uniq)


def reads(out, g, rec, x, n, a, col, nf, rng):
    """simulated reads of one sequence (x: base codes, 4 = not ACGT), circular unless --linear"""
    nr = int(round(a.cov * n / a.len))
    lens = np.minimum(np.round(a.len * np.exp(a.sd * rng.standard_normal(nr))).astype(np.int64), n)
    lens = np.maximum(lens, a.k)
    xx = np.concatenate([x, x]) if not a.linear else x
    for _ in range(nr):
        ln = int(lens[_])
        p = int(rng.integers(0, n if not a.linear else n - ln + 1))
        r = xx[p : p + ln].copy()
        if a.error > 0:
            e = np.nonzero(rng.random(ln) < a.error)[0]
            r[e] = np.where(r[e] < 4, (r[e] + rng.integers(1, 4, len(e))) % 4, r[e])
        m = ln - a.k + 1
        code = np.zeros(m, dtype=np.int64)
        bad = np.zeros(m, dtype=bool)
        for i in range(a.k):
            code = code * 4 + np.minimum(r[i : i + m], 3)
            bad |= r[i : i + m] > 3
        row = np.bincount(col[code[~bad]], minlength=nf)
        out.write(f"{g}|{rec}|{p}|{ln}\t" + "\t".join(map(str, row)) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fasta", nargs="+")
    ap.add_argument("--len", type=int, required=True, help="window length (bp)")
    ap.add_argument("--step", type=int, help="distance between window starts (bp)")
    ap.add_argument("--cov", type=float, help="simulate reads to this coverage instead of tiling windows")
    ap.add_argument("--sd", type=float, default=0.5, help="reads: log-sd of the read length (0.5)")
    ap.add_argument("--error", type=float, default=0.0, help="reads: substitution rate (0)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k", type=int, default=4, help="k-mer length (4)")
    ap.add_argument("--linear", action="store_true", help="no windows across the end of a sequence")
    a = ap.parse_args()
    if (a.step is None) == (a.cov is None):
        ap.error("give one of --step (tiled windows) and --cov (simulated reads)")
    k, L, S = a.k, a.len, a.step or a.len
    col, nf = canonical_map(k)
    lut = np.full(256, 4, dtype=np.int64)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
        lut[c + 32] = i
    out = sys.stdout
    out.write("id\t" + "\t".join(f"k{j}" for j in range(nf)) + "\n")
    B = gcd(L, S)   # windows are sums of whole blocks of B bp
    rng = np.random.default_rng(a.seed)
    for fn in a.fasta:
        b = os.path.basename(fn)
        g = b.split("_genomic")[0] if "_genomic" in b else b.split(".")[0]
        for rec, seq in read_fasta(fn):
            n = len(seq)
            if n < L:
                continue
            s = np.frombuffer(seq.encode(), dtype=np.uint8)
            if a.cov:
                reads(out, g, rec, lut[s], n, a, col, nf, rng)
                continue
            if not a.linear:
                s = np.concatenate([s, s[: L + k]])
            x = lut[s]
            m = len(x) - k + 1
            code = np.zeros(m, dtype=np.int64)
            bad = np.zeros(m, dtype=bool)
            for i in range(k):
                code = code * 4 + np.minimum(x[i : i + m], 3)
                bad |= x[i : i + m] > 3
            starts = np.arange(0, n if not a.linear else n - L + 1, S)
            # k-mers starting at p, binned by block p // B; only k-mers that lie inside the sequence (or its
            # circular extension) are counted
            nb = (len(x) + B - 1) // B
            ok = ~bad
            pos = np.nonzero(ok)[0]
            blk = np.bincount((pos // B) * nf + col[code[ok]], minlength=nb * nf).reshape(nb, nf)
            cum = np.vstack([np.zeros((1, nf), dtype=np.int64), np.cumsum(blk, axis=0)])
            # window [p, p+L) keeps k-mers starting in [p, p+L-k]: whole blocks [p, p+L), minus the k-1 starts at
            # the end whose k-mers run past the window
            W = cum[(starts + L) // B] - cum[starts // B]
            for j in range(1, k):
                q = starts + L - j
                keep = q < m
                keep[keep] = ok[q[keep]]
                W[keep, col[code[q[keep]]]] -= 1
            for p, row in zip(starts, W):
                out.write(f"{g}|{rec}|{p}\t" + "\t".join(map(str, row)) + "\n")
        sys.stderr.write(f"{fn}: {g}\n")


if __name__ == "__main__":
    main()
