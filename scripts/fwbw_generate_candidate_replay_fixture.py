#!/usr/bin/env python3
"""Generate FwBw production-real candidate replay cases from an actual MMseqs2 search.

The output TSV is consumed by fwbw_gpu_baseline_test via:
  --production-candidate-replay TSV --production-candidate-replay-only

It intentionally stores the aligned query/target windows from MMseqs2 hits, not
synthetic tiled sequences, so the FwBw harness can replay real search candidates
while staying deterministic and CPU-build-safe.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

AA_RE = re.compile(r"[^A-Za-z*.-]")


@dataclass
class Hit:
    rank: int
    query_id: str
    target_id: str
    evalue: str
    bits: str
    aln_len: int
    qstart: int
    qend: int
    tstart: int
    tend: int
    pident: str
    query_seq: str
    target_seq: str


def fasta_aliases(identifier: str) -> List[str]:
    aliases = [identifier]
    pipe = identifier.split("|")
    # MMseqs2's default FASTA identifier handling commonly normalizes
    # tr|A0A...|NAME / sp|P...|NAME headers to the accession token.
    if len(pipe) >= 2 and pipe[1]:
        aliases.append(pipe[1])
    if len(pipe) >= 3 and pipe[2]:
        aliases.append(pipe[2])
    return list(dict.fromkeys(aliases))


def fasta_records(path: Path) -> Dict[str, str]:
    raw_records: Dict[str, List[str]] = {}
    current: str | None = None
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                current = line[1:].split()[0]
                raw_records[current] = []
            elif current is not None:
                raw_records[current].append(line)

    records: Dict[str, str] = {}
    for identifier, parts in raw_records.items():
        seq = "".join(parts).upper()
        for alias in fasta_aliases(identifier):
            records.setdefault(alias, seq)
    return records


def clean_window(seq: str) -> str:
    return AA_RE.sub("", seq.upper()).replace(".", "").replace("-", "")


def slice_1based(seq: str, start: int, end: int) -> str:
    if start <= 0 or end <= 0:
        return ""
    lo = min(start, end) - 1
    hi = max(start, end)
    return clean_window(seq[lo:hi])


def safe_id(value: str, limit: int = 72) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_").lower()
    return (out or "candidate")[:limit]


def run_mmseqs(mmseqs: str, query: Path, target: Path, tmp: Path, raw_out: Path, max_seqs: int, sensitivity: float) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    fields = "query,target,evalue,bits,alnlen,qstart,qend,tstart,tend,pident"
    cmd = [
        mmseqs,
        "easy-search",
        str(query),
        str(target),
        str(raw_out),
        str(tmp),
        "--format-output",
        fields,
        "--max-seqs",
        str(max_seqs),
        "-s",
        str(sensitivity),
    ]
    subprocess.run(cmd, check=True)


def parse_hits(raw_out: Path, queries: Dict[str, str], targets: Dict[str, str], max_len: int, min_len: int) -> List[Hit]:
    hits: List[Hit] = []
    seen: set[Tuple[str, str, int, int, int, int]] = set()
    with raw_out.open() as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            query_id, target_id, evalue, bits, aln_len_s, qstart_s, qend_s, tstart_s, tend_s, pident = parts[:10]
            if query_id not in queries or target_id not in targets:
                continue
            try:
                aln_len = int(float(aln_len_s))
                qstart, qend = int(float(qstart_s)), int(float(qend_s))
                tstart, tend = int(float(tstart_s)), int(float(tend_s))
            except ValueError:
                continue
            query_seq = slice_1based(queries[query_id], qstart, qend)
            target_seq = slice_1based(targets[target_id], tstart, tend)
            if len(query_seq) < min_len or len(target_seq) < min_len:
                continue
            if len(query_seq) > max_len or len(target_seq) > max_len:
                continue
            key = (query_id, target_id, qstart, qend, tstart, tend)
            if key in seen:
                continue
            seen.add(key)
            hits.append(Hit(
                rank=len(hits) + 1,
                query_id=query_id,
                target_id=target_id,
                evalue=evalue,
                bits=bits,
                aln_len=aln_len,
                qstart=qstart,
                qend=qend,
                tstart=tstart,
                tend=tend,
                pident=pident,
                query_seq=query_seq,
                target_seq=target_seq,
            ))
    return hits


def select_representative(hits: List[Hit], max_candidates: int) -> List[Hit]:
    if len(hits) <= max_candidates:
        return hits
    # Keep top-ranking hits but avoid only one tiny shape: greedily prefer diverse
    # cell counts over the actual MMseqs2 rank order.
    selected: List[Hit] = []
    bins = [(0, 16_000), (16_000, 64_000), (64_000, 102_400)]
    for lo, hi in bins:
        for hit in hits:
            cells = len(hit.query_seq) * len(hit.target_seq)
            if lo <= cells < hi and hit not in selected:
                selected.append(hit)
                break
    for hit in hits:
        if hit not in selected:
            selected.append(hit)
        if len(selected) >= max_candidates:
            break
    selected.sort(key=lambda h: h.rank)
    return selected


def write_fixture(path: Path, hits: List[Hit], source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        out.write("caseId\tqueryId\ttargetId\tqueryStart\tqueryEnd\ttargetStart\ttargetEnd\trank\tevalue\tbits\talnLen\tpident\tsource\tquerySeq\ttargetSeq\n")
        for out_rank, hit in enumerate(hits, start=1):
            case_id = f"mmseqs_replay_{out_rank:03d}_{safe_id(hit.query_id)}_vs_{safe_id(hit.target_id)}"
            row = [
                case_id,
                hit.query_id,
                hit.target_id,
                str(hit.qstart),
                str(hit.qend),
                str(hit.tstart),
                str(hit.tend),
                str(hit.rank),
                hit.evalue,
                hit.bits,
                str(hit.aln_len),
                hit.pident,
                source,
                hit.query_seq,
                hit.target_seq,
            ]
            out.write("\t".join(row) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mmseqs", default=os.environ.get("MMSEQS", "mmseqs"))
    parser.add_argument("--query-fasta", type=Path, default=Path("examples/QUERY.fasta"))
    parser.add_argument("--target-fasta", type=Path, default=Path("examples/DB.fasta"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path, default=None)
    parser.add_argument("--tmp", type=Path, default=Path("tmp/fwbw_candidate_replay_mmseqs"))
    parser.add_argument("--max-seqs", type=int, default=200)
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--max-len", type=int, default=320)
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--reuse-raw", action="store_true")
    args = parser.parse_args()

    mmseqs = shutil.which(args.mmseqs) or args.mmseqs
    raw_out = args.raw_out or args.out.with_suffix(".mmseqs.tsv")
    if not args.reuse_raw:
        run_mmseqs(mmseqs, args.query_fasta, args.target_fasta, args.tmp, raw_out, args.max_seqs, args.sensitivity)

    queries = fasta_records(args.query_fasta)
    targets = fasta_records(args.target_fasta)
    hits = parse_hits(raw_out, queries, targets, args.max_len, args.min_len)
    hits = select_representative(hits, args.max_candidates)
    if not hits:
        print("no replayable MMseqs2 candidate windows found", file=sys.stderr)
        return 2
    write_fixture(args.out, hits, f"mmseqs_easy_search:{args.query_fasta.name}_vs_{args.target_fasta.name}")
    print(f"wrote {len(hits)} candidate replay cases to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
