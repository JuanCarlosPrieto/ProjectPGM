"""Train and evaluate a single reproducible scVAE paper experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from scvae.models.gmvae import LIKELIHOODS, CountModel

# Hidden width, latent dimension, number of mixture components, warm-up epochs.
PRESETS = {
    "pbmc": (100, 100, 9, 200),
    "tcga": (1000, 50, 29, 0),
    "gtex": (1000, 50, 31, 0),
    "mbc20k": (250, 25, 10, 0),
    "mbc": (250, 25, 10, 0),
}


class BrainMatrix:
    """Read 10x compressed columns (cells) in bounded memory, including int64 offsets."""

    def __init__(self, path):
        import h5py

        self.file = h5py.File(path, "r")
        self.group = self.file["mm10"]
        self.shape = tuple(reversed(self.group["shape"][:]))
        self.ptr = self.group["indptr"][:]
        self.indices = self.group["indices"]
        self.values = self.group["data"]

    def __getitem__(self, rows):
        rows = np.asarray(rows)
        starts, ends = self.ptr[rows], self.ptr[rows + 1]
        ptr = np.r_[0, np.cumsum(ends - starts)]
        indices = np.empty(ptr[-1], dtype="int32")
        data = np.empty(ptr[-1], dtype="float32")
        for i in np.argsort(starts):
            span = slice(starts[i], ends[i])
            indices[ptr[i] : ptr[i + 1]] = self.indices[span]
            data[ptr[i] : ptr[i + 1]] = self.values[span]
        return sparse.csr_matrix((data, indices, ptr), shape=(len(rows), self.shape[1]))


def load(dataset):
    if dataset.startswith("mbc"):
        matrix = BrainMatrix(next((Path("data/raw") / dataset).glob("*.h5")))
        if dataset == "mbc20k":
            full = sparse.csr_matrix(
                (matrix.values[:].astype("float32"), matrix.indices[:], matrix.ptr),
                shape=matrix.shape,
            )
            matrix.file.close()
            matrix = full
        return matrix, None
    directory = Path("data/processed") / dataset
    return sparse.load_npz(directory / "counts.npz"), np.load(
        directory / "metadata.npz"
    )["labels"]


def metrics(labels, predicted):
    valid = labels != "No class"
    if np.unique(labels[valid]).size < 2:
        return {}
    return {
        "ari": adjusted_rand_score(labels[valid], predicted[valid]),
        "ami": adjusted_mutual_info_score(labels[valid], predicted[valid]),
    }


def batches(indices, size):
    # Avoid a one-cell training batch, which has undefined batch-normalisation variance.
    chunks = list(np.array_split(indices, max(1, (len(indices) + size - 1) // size)))
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate(chunks[-2:])
        chunks.pop()
    return chunks


def run(args):
    width, latent, clusters, warmup = PRESETS[args.dataset]
    if args.model == "fa" and args.dataset == "pbmc":
        width, latent = 1000, 25
    hidden = args.hidden or [width, width]
    latent = args.latent or latent
    clusters = args.clusters or clusters
    warmup = warmup if args.warmup is None else args.warmup
    matrix, labels = load(args.dataset)
    reference = args.protocol == "paper"
    split_seed = (
        args.split_seed if args.split_seed is not None else (42 if reference else 7)
    )
    if reference:
        rng = np.random.RandomState(split_seed)
    else:
        rng = np.random.default_rng(split_seed)
    indices = rng.permutation(matrix.shape[0])[: args.cells]
    train_val = int(0.90 * len(indices))
    n_train = int(0.90 * train_val) if reference else int(0.81 * len(indices))
    train, val, test = np.split(indices, [n_train, train_val])
    if args.full_data:
        train = val = test = indices
    if len(train) < max(2, clusters) or not len(val) or not len(test):
        raise ValueError("Too few cells for the requested split and clusters")
    genes = np.arange(matrix.shape[1])
    if args.genes and args.genes < len(genes):
        block = matrix[train]
        variances = np.asarray(
            block.power(2).mean(0) - np.square(block.mean(0))
        ).ravel()
        genes = np.sort(np.argsort(variances)[-args.genes :])
        if sparse.issparse(matrix):
            matrix = matrix[:, genes]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Choose an empty output directory: {output}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CountModel(
        len(genes),
        hidden,
        latent,
        args.likelihood,
        clusters if args.model == "gmvae" else 1,
        args.model == "fa",
        reference,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    def inputs(ids):
        x = matrix[ids]
        if x.shape[1] != len(genes):
            x = x[:, genes]
        return torch.as_tensor(x.toarray(), dtype=torch.float32, device=device)

    @torch.no_grad()
    def evaluate(ids, collect=False):
        model.eval()
        total, latent_batches, predictions = 0.0, [], []
        for batch in batches(ids, args.batch_size):
            rec, kl, z, q = model(inputs(batch))
            total += (rec - kl).sum().item()
            if collect:
                latent_batches.append(z.cpu().numpy())
                predictions.append(q.argmax(-1).cpu().numpy())
        if collect:
            return (
                total / len(ids),
                np.concatenate(latent_batches),
                np.concatenate(predictions),
            )
        return total / len(ids)

    best, best_epoch = -np.inf, None
    history = []
    best_weights = None
    state_file = output / "training.pt"
    config = {k: v for k, v in vars(args).items() if k not in {"resume", "output"}}
    if args.resume and state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Resume requires identical experiment arguments")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        best_weights = state["best_weights"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        rng.bit_generator.state = state["numpy_rng"]
        del state
    elif args.resume and any(output.iterdir()):
        raise FileNotFoundError("No training checkpoint to resume")
    for epoch in range(len(history), args.epochs):
        model.train()
        beta = min(1.0, epoch / warmup) if warmup else 1.0
        for batch in batches(rng.permutation(train), args.batch_size):
            optimizer.zero_grad()
            rec, kl, _, _ = model(inputs(batch))
            loss = (beta * kl - rec).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite objective at epoch {epoch + 1}")
            loss.backward()
            if reference:
                torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
            optimizer.step()
        score = evaluate(val)
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch + 1
            best_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if (epoch + 1) % args.checkpoint_every == 0 or epoch + 1 == args.epochs:
            torch.save(
                {
                    "config": config,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "best": best,
                    "best_epoch": best_epoch,
                    "best_weights": best_weights,
                    "torch_rng": torch.get_rng_state(),
                    "numpy_rng": rng.bit_generator.state,
                    "cuda_rng": torch.cuda.get_rng_state()
                    if device.type == "cuda"
                    else None,
                },
                state_file.with_suffix(".tmp"),
            )
            state_file.with_suffix(".tmp").replace(state_file)
    model.load_state_dict(best_weights)
    torch.save(best_weights, output / "best.pt")
    elbo, z, intrinsic = evaluate(test, collect=True)
    info = dict(
        vars(args),
        output=str(output),
        hidden=hidden,
        latent=latent,
        clusters=clusters,
        warmup=warmup,
        split_seed=split_seed,
        n_genes=len(genes),
        n_train=len(train),
        n_validation=len(val),
        n_test=len(test),
        best_epoch=best_epoch,
        elbo=elbo,
        validation_elbo=best,
        device=str(device),
    )
    arrays = {
        "test": test,
        "train": train,
        "validation": val,
        "genes": genes,
        "embedding": z,
        "components": intrinsic,
        "validation_history": history,
    }
    if labels is not None:
        _, z_train, _ = evaluate(train, collect=True)
        clusterer = (
            MiniBatchKMeans(
                n_clusters=clusters, batch_size=100, n_init=10, random_state=args.seed
            )
            if len(train) > 10000
            else KMeans(n_clusters=clusters, n_init=10, random_state=args.seed)
        )
        predicted = clusterer.fit(z_train).predict(z)
        info["kmeans"] = metrics(labels[test], predicted)
        if args.model == "gmvae":
            info["mixture"] = metrics(labels[test], intrinsic)
        arrays.update(labels=labels[test], kmeans=predicted)
    np.savez_compressed(output / "evaluation.npz", **arrays)
    (output / "metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print(json.dumps(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PRESETS)
    parser.add_argument("--model", choices=["vae", "gmvae", "fa"], default="gmvae")
    parser.add_argument("--likelihood", choices=LIKELIHOODS, default="nb")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--protocol", choices=["paper", "pilot"], default="paper")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--hidden", type=int, nargs="+")
    for option in ["latent", "clusters", "cells", "genes", "warmup"]:
        parser.add_argument("--" + option, type=int)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint_every < 1 or args.batch_size < 2 or args.epochs < 1:
        parser.error("Use batch-size >= 2 and epochs >= 1")
    run(args)


if __name__ == "__main__":
    main()
