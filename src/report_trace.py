"""Verify UCI dataset 133 and inspect support without touching any RL outcome."""

import os
from collections import Counter
from gzip import GzipFile
from pathlib import Path
from zipfile import ZipFile

from replay_core import STAGE, file_hash, pin, save_csv

DIGEST = "c5b8295caef74a6ed592e743c1c92c488e44a1e3c0287ed6940f3778a83df708"


def rows():
    source = Path(os.environ["TRACE_ZIP"])
    assert file_hash(source) == DIGEST
    with (
        ZipFile(source) as archive,
        archive.open("msnbc990928.seq.gz") as data,
        GzipFile(fileobj=data) as f,
    ):
        assert f.readline().startswith(b"% Different categories")
        head = next(t for t in f if t.strip()).decode().split()
        assert len(head) == 17 and head[12:14] == ["msn-sports", "sports"]
        renamed = [s if s != "msn-sports" else "sports" for s in head]
        names = list(dict.fromkeys(renamed))
        assert len(names) == 16
        code = {str(i + 1).encode(): names.index(s) for i, s in enumerate(renamed)}
        assert next(t for t in f if t.strip()).startswith(b"% Sequences")
        for line in f:
            if line.strip():
                yield bytes(code[s] for s in line.split())


def audit():
    lengths = Counter(map(len, rows()))
    result = [
        dict(
            threshold=k,
            sequences=sum(v for size, v in lengths.items() if size >= k),
            total_events=sum(size * v for size, v in lengths.items()),
            sha256=DIGEST,
        )
        for k in (1, 32, 48, 64, 96, 128)
    ]
    save_csv(STAGE / "trace_support.csv", result)
    print([(r["threshold"], r["sequences"]) for r in result], "events", result[0]["total_events"])


if __name__ == "__main__":
    pin()
    audit()
