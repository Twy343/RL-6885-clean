"""Recompute the adjusted intervals from the published sampling units."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
AUDITS = (
    ("inventory", "final", "report/inventory_final.csv", "intervals", 51),
    ("comparison_audit", "all", "comparison/comparison_checks.csv", "endpoints", 29),
    ("followup_audit", "all", "followup/followup_checks.csv", "endpoints", 18),
)


def verify_files():
    manifest = {}
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        manifest[ROOT / name] = digest
    files = {p for p in RESULTS.glob("*/*") if p.is_file()}
    if files != set(manifest):
        raise ValueError(f"Unexpected or missing result files: {files ^ set(manifest)}")
    for path, expected in manifest.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {path.name}")
    print(f"Verified {len(files)} result files.", flush=True)


def compare_csv(actual, expected):
    with actual.open() as a, expected.open() as b:
        for i, (left, right) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True)):
            for x, y in zip(left, right, strict=True):
                if x != y and not abs(float(x) - float(y)) < 1e-12:
                    raise ValueError(f"{actual.name}, row {i + 1}: {x} != {y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Redraw all figures in build/check")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that numerical assertions are enabled.")
    verify_files()
    stage = ROOT / "build" / "check"
    stage.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        REPLAY_STAGE=str(stage),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR=str(stage / "mpl"),
    )
    for key in ("REPORT_ARCHIVE", "COMPARISON_ARCHIVE", "FOLLOWUP_ARCHIVE", "PYTHONOPTIMIZE"):
        env.pop(key, None)

    def run(worker, mode):
        script = ROOT / "src" / f"report_{worker}.py"
        subprocess.run([sys.executable, "-B", str(script), mode], cwd=ROOT, env=env, check=True)

    run("followup_control", "check")
    run("j", "report")
    for filename in ("synthetic_check.csv", "j_primary.csv", "j_pairs.csv"):
        compare_csv(stage / filename, RESULTS / "followup" / filename)
    total = 0
    for worker, mode, receipt, field, count in AUDITS:
        run(worker, mode)
        output = stage / Path(receipt).name
        compare_csv(output, RESULTS / receipt)
        with output.open() as f:
            assert sum(int(row[field]) for row in csv.DictReader(f)) == count
        total += count
    print(f"Verified {total} adjusted comparisons.", flush=True)
    if args.figures:
        for worker in ("figures", "comparison_figures", "followup_figures"):
            run(worker, "all")
        print(f"Figures saved to {stage}")


if __name__ == "__main__":
    main()
