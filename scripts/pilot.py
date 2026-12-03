"""PBMC Figure 2 model families on a small, fixed, real-data protocol."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path


def train(item):
    model, law, seed = item
    name = f"{model}_{seed}" if law == "nb" else f"{model}_{law}_{seed}"
    dest = Path("results/protocol") / name
    if (dest / "metrics.json").exists():
        return
    cmd = [
        sys.executable,
        "-m",
        "scvae.replicate",
        "pbmc",
        "--model",
        model,
        "--likelihood",
        law,
        "--seed",
        str(seed),
        "--cells",
        "4500",
        "--genes",
        "512",
        "--epochs",
        "20",
        "--hidden",
        "64",
        "64",
        "--latent",
        "16",
        "--warmup",
        "5",
        "--output",
        str(dest),
    ]
    if (dest / "training.pt").exists():
        cmd.append("--resume")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        list(
            pool.map(
                train,
                product(
                    ["vae", "gmvae"], ["p", "zip", "zinb", "pcp", "cp", "nb"], [1, 2, 3]
                ),
            )
        )
