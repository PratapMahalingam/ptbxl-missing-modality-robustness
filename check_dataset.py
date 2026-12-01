"""Verify a PTB-XL folder: required files, record counts, SHA256SUMS for the files this study reads.
Usage: python check_dataset.py /path/to/ptb-xl-1.0.3"""
import hashlib, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]); ok = True
def bad(msg):
    global ok; ok = False; print("PROBLEM:", msg)
for f in ("ptbxl_database.csv", "scp_statements.csv", "SHA256SUMS.txt", "LICENSE.txt"):
    if not (root / f).exists(): bad(f"missing {f}")
if not ok: sys.exit(1)
db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
print("records in metadata:", len(db), "| patients:", db.patient_id.nunique())
if len(db) != 21799: bad(f"expected 21,799 records for v1.0.3, found {len(db)}")
missing = [f for f in db.filename_lr if not (root / f"{f}.hea").exists() or not (root / f"{f}.dat").exists()]
if missing: bad(f"{len(missing)} 100 Hz records missing .hea/.dat, e.g. {missing[:3]}")
sums = {}
for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) == 2: sums[parts[1].lstrip("*")] = parts[0]
need = ["ptbxl_database.csv", "scp_statements.csv"] + [f"{f}.{e}" for f in db.filename_lr for e in ("hea", "dat")]
n_checked = 0
for rel in need:
    if rel not in sums: bad(f"{rel} not listed in SHA256SUMS.txt"); continue
    p = root / rel
    if not p.exists(): continue
    if hashlib.sha256(p.read_bytes()).hexdigest() != sums[rel]: bad(f"checksum mismatch: {rel}")
    n_checked += 1
print(f"checksums verified for {n_checked} of {len(need)} files read by the study")
print("OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
