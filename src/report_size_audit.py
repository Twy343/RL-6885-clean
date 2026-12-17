"""Check each nested panel, including choices lost by taking block averages."""

import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from replay_core import STAGE, pin, save_csv


def collect(root):
    scores = []
    for i in range(16):
        with np.load(root / f"size_panel_{i:02d}.npz") as z:
            assert np.array_equal(z["ids"], 7600000 + 2048 * i + np.arange(2048))
            scores.append(z["data"])
    x = np.concatenate(scores)
    assert x.shape == (32768, 2, 2, 5)
    exact = x[:, :, 0]
    for j, p in ((1, 0.09), (2, 0.25)):
        assert np.max(abs(exact[..., j] - (1 - p) * exact[..., 0] - p * exact[..., 3])) < 1e-12
    out = {}
    with np.load(root / "size_choices.npz") as z:
        for j, n in enumerate((4, 16, 64, 256)):
            panels = x.reshape(-1, n, 2, 2, 5).sum(axis=1) / n
            picked = panels > 1e-11
            tied = abs(panels) <= 1e-11
            for key, items in (("picked", picked), ("ties", tied)):
                freq = items.reshape(128, -1, 2, 2, 5).mean(axis=1)
                assert np.array_equal(freq, z[key][..., j])
            out[n] = np.where(tied, 0, np.where(picked, 1, -1)).astype(np.int8)
    return out


if __name__ == "__main__":
    pin()
    a, b = Path(os.environ["REPORT_SOURCE"]), STAGE
    assert a.resolve() != b.resolve()
    left, right = collect(a), collect(b)
    checks = []
    for n, choices in left.items():
        assert np.array_equal(choices, right[n])
        checks.append(
            dict(
                width=n,
                choices=choices.size,
                ties=int((choices == 0).sum()),
                forecast=int((choices > 0).sum()),
                identical=True,
                sha256=sha256(choices.tobytes()).hexdigest(),
            )
        )
    assert sum(x["choices"] for x in checks) == 217600
    print(checks)
    save_csv(b / "size_decisions.csv", checks)
