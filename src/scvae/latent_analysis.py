"""Rank held-out latent dimensions by mean Gaussian KL, and relate them to classes (S3/S8)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scvae.models.gmvae import CountModel
from scvae.replicate import batches, load


@torch.no_grad()
def analyse(folder):
    run = json.loads((folder / "metrics.json").read_text())
    arrays = np.load(folder / "evaluation.npz")
    test, genes = arrays["test"], arrays["genes"]
    matrix, labels = load(run["dataset"])
    k = run["clusters"] if run["model"] == "gmvae" else 1
    model = CountModel(
        len(genes),
        run["hidden"],
        run["latent"],
        run["likelihood"],
        k,
        run["model"] == "fa",
        run.get("protocol") == "paper",
    )
    model.load_state_dict(
        torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    totals = np.zeros(run["latent"], dtype="float64")
    for indices in batches(test, run["batch_size"]):
        x = torch.from_numpy(matrix[indices][:, genes].toarray()).float()
        features = model.input(x)
        if k > 1:
            q = model.class_head(model.class_encoder(x)).softmax(-1)
        for j in range(k):
            h = features + model.class_offset.weight[j] if k > 1 else features
            mean, log_std = model.posterior(model.encoder(h)).chunk(2, -1)
            scale = F.softplus(model.prior_scale[j]) if k > 1 else torch.ones_like(mean)
            delta = log_std.clamp(-10, 8) - scale.log()
            diff = (mean - (model.prior_mean[j] if k > 1 else 0)) / scale
            kl = 0.5 * (diff.square() + (2 * delta).expm1() - 2 * delta)
            totals += ((q[:, j, None] * kl if k > 1 else kl).sum(0)).numpy()
    order = np.argsort(totals)
    pd.DataFrame({"dimension": order, "mean_kl": totals[order] / len(test)}).to_csv(
        folder / "latent_kl.csv", index=False
    )
    if labels is not None:
        z = arrays["embedding"]
        frame = pd.DataFrame(z[:, order], columns=[f"z{i}" for i in order])
        frame["class"] = labels[test]
        frame.groupby("class").mean().to_csv(folder / "class_latent_means.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    analyse(p.parse_args().folder)
