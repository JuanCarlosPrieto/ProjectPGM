"""Summarise matched runs and plot the median-ELBO latent space for each group."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def report(root, output):
    rows = []
    for path in sorted(root.rglob("metrics.json")):
        run = json.loads(path.read_text())
        for method in ["mixture", "kmeans"] if run.get("mixture") else ["kmeans"]:
            row = {
                k: v for k, v in run.items() if k not in ["mixture", "kmeans", "output"]
            }
            row.update(
                run.get(method, {}),
                assignment=method if method in run else "unlabelled",
                folder=str(path.parent),
                hidden="x".join(map(str, run["hidden"])),
            )
            rows.append(row)
    if not rows:
        raise ValueError(f"No completed runs under {root}")
    output.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(output / "runs.csv", index=False)
    if "protocol" not in data:
        data["protocol"] = "pilot"
    data["protocol"] = data["protocol"].fillna("pilot")
    protocol = [
        "dataset",
        "n_train",
        "n_validation",
        "n_test",
        "n_genes",
        "full_data",
        "split_seed",
        "epochs",
        "warmup",
        "batch_size",
        "hidden",
        "latent",
        "clusters",
        "protocol",
    ]
    combined = []
    for i, (setting, frame) in enumerate(data.groupby(protocol, sort=True)):
        if frame.duplicated(["model", "likelihood", "seed", "assignment"]).any():
            raise ValueError(
                "Duplicate seed for the same configuration. Use a single study directory."
            )
        measures = [m for m in ["elbo", "ari", "ami"] if m in frame]
        for keys, runs in frame.groupby(["model", "likelihood", "assignment"]):
            line = dict(zip(protocol, setting))
            line.update(zip(["model", "likelihood", "assignment"], keys))
            line["n_runs"] = len(runs)
            for m in measures:
                line[m + "_mean"] = runs[m].mean()
                line[m + "_sd"] = runs[m].std(ddof=1)
            combined.append(line)
        if "ari" in frame and frame.ari.notna().any():
            fig, ax = plt.subplots(figsize=(8, 5))
            for key, group in frame.groupby(["model", "likelihood", "assignment"]):
                ax.errorbar(
                    group.elbo.mean(),
                    group.ari.mean(),
                    xerr=group.elbo.std() if len(group) > 1 else None,
                    yerr=group.ari.std() if len(group) > 1 else None,
                    fmt="o",
                    label="/".join(key),
                )
            ax.set(
                xlabel="Mean ELBO per cell",
                ylabel="Adjusted Rand index",
                title=f"{setting[0]} · {setting[3]} evaluation cells · {setting[4]} genes",
            )
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
            fig.savefig(output / f"comparison_{i}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
        candidates = frame[
            (frame.model == "gmvae")
            & (frame.likelihood == ("zinb" if setting[0] in ["mbc", "gtex"] else "nb"))
        ]
        candidates = candidates.drop_duplicates("folder").sort_values("elbo")
        if len(candidates):
            chosen = candidates.iloc[len(candidates) // 2]
            arrays = np.load(Path(chosen.folder) / "evaluation.npz")
            z = arrays["embedding"]
            if len(z) < 3:
                continue
            xy = (
                z
                if z.shape[1] == 2
                else TSNE(
                    n_components=2,
                    random_state=7,
                    init="random",
                    perplexity=min(30, len(z) - 1),
                ).fit_transform(z)
            )
            labels = arrays["labels"] if "labels" in arrays else arrays["components"]
            fig, ax = plt.subplots(figsize=(7, 5))
            for label in np.unique(labels):
                part = xy[labels == label]
                ax.scatter(*part.T, s=4, label=str(label), alpha=0.65)
            ax.set(
                title=f"{setting[0]} · {chosen.model.upper()}-{chosen.likelihood.upper()} · seed {chosen.seed}",
                xlabel="Latent coordinate 1" if z.shape[1] == 2 else "t-SNE 1",
                ylabel="Latent coordinate 2" if z.shape[1] == 2 else "t-SNE 2",
            )
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
            fig.savefig(output / f"embedding_{i}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
    pd.DataFrame(combined).to_csv(output / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.root, a.output)
