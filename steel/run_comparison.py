"""Evaluate each checkpoint in a fresh single-threaded process."""

import subprocess, sys, json, os
from pathlib import Path


def evaluate(name, size, split):
    cmd = [sys.executable, "measure.py", name, str(size), split]
    out = subprocess.check_output(
        cmd,
        text=True,
        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
    )
    row = json.loads(out.splitlines()[-1])
    print(name, size, split, row["map50"], flush=True)
    return row


def run():
    sweep = [evaluate("reference", s, "val") for s in [128, 160, 192, 224]]
    best = max(sweep, key=lambda r: r["map50"])["size"]
    scores = [
        evaluate(n, 160, "test")
        for n in ("nano", "plain", "small", "region", "reference")
    ]
    if best != 160:
        scores.append(evaluate("reference", best, "test"))
    Path("comparison.json").write_text(
        json.dumps(dict(validation=sweep, chosen_size=best, test=scores), indent=2)
    )


if __name__ == "__main__":
    run()
