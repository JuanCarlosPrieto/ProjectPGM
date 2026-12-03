"""Generate or execute a reproducible experiment grid. Completed runs are skipped."""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

from scvae.models.gmvae import LIKELIHOODS
from scvae.replicate import PRESETS


def grid(study, dataset):
    if study == "figure2":
        for model, law in itertools.product(
            ["vae", "gmvae"], ["p", "nb", "zip", "zinb", "pcp", "cp"]
        ):
            yield f"{model}_{law}", ["--model", model, "--likelihood", law]
    elif study == "likelihoods":
        for model, law in itertools.product(["vae", "gmvae", "fa"], LIKELIHOODS):
            yield f"{model}_{law}", ["--model", model, "--likelihood", law]
    elif study == "architecture":
        for model, layers, width, latent in itertools.product(
            ["vae", "fa"], [1, 2], [100, 250, 500, 1000], [10, 25, 50, 100]
        ):
            yield (
                f"{model}_{layers}x{width}_z{latent}",
                [
                    "--model",
                    model,
                    "--hidden",
                    *([str(width)] * layers),
                    "--latent",
                    str(latent),
                ],
            )
    elif study == "components":
        for k in range(5, 14):
            yield f"gmvae_nb_k{k}", ["--clusters", str(k)]
    elif study == "two-dimensional":
        yield "gmvae_nb_z2", ["--latent", "2"]
    elif study == "full-data":
        yield "gmvae_nb_all", ["--full-data"]
    else:
        law = "zinb" if dataset in {"gtex", "mbc"} else "nb"
        yield f"gmvae_{law}", ["--likelihood", law]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=PRESETS)
    p.add_argument(
        "study",
        choices=[
            "best",
            "figure2",
            "likelihoods",
            "architecture",
            "components",
            "full-data",
            "two-dimensional",
        ],
    )
    p.add_argument("--execute", action="store_true")
    p.add_argument("--root", type=Path, default=Path("results/paper"))
    args = p.parse_args()
    for name, options in grid(args.study, args.dataset):
        for seed in [1, 2, 3]:
            dest = args.root / args.dataset / args.study / f"{name}_s{seed}"
            cmd = [
                sys.executable,
                "-m",
                "scvae.replicate",
                args.dataset,
                *options,
                "--seed",
                str(seed),
                "--output",
                str(dest),
            ]
            print(subprocess.list2cmdline(cmd), flush=True)
            if args.execute and not (dest / "metrics.json").is_file():
                if (dest / "training.pt").exists():
                    cmd.append("--resume")
                subprocess.run(cmd, check=True)
