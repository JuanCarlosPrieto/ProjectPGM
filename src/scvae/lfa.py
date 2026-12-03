"""Linear factor-analysis baseline on log1p CPM, fitted on training samples only."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import FactorAnalysis

from scvae.replicate import load, metrics


def run(dataset, seed, output):
    counts, labels = load(dataset)
    if labels is None:
        raise ValueError("This clustering baseline needs reference labels")
    n_train_val = int(0.9 * len(labels))
    train, _, test = np.split(
        np.random.RandomState(42).permutation(len(labels)),
        [int(0.9 * n_train_val), n_train_val],
    )
    cpm = counts.multiply(1e6 / np.maximum(counts.sum(1).A, 1)).tocsr()
    cpm.data = np.log1p(cpm.data)
    if dataset == "pbmc":
        from scvae.sparse_factors import factor_scores

        train_z, test_z, iterations = factor_scores(cpm[train], cpm[test], 25, seed)
    else:
        model = FactorAnalysis(n_components=25, random_state=seed)
        train_z = model.fit_transform(cpm[train].toarray())
        test_z = model.transform(cpm[test].toarray())
        iterations = model.n_iter_
    k = len(set(labels) - {"No class"})
    clusterer = (
        MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=100, random_state=seed)
        if len(train) > 10000
        else KMeans(n_clusters=k, n_init=10, random_state=seed)
    )
    scores = metrics(labels[test], clusterer.fit(train_z).predict(test_z))
    result = dict(
        dataset=dataset,
        model="lfa",
        seed=seed,
        split_seed=42,
        n_test=len(test),
        n_train=len(train),
        n_genes=counts.shape[1],
        iterations=iterations,
        **scores,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["pbmc", "tcga", "gtex"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.dataset, a.seed, a.output)
