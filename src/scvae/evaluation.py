
"""Evaluate trained VAEs on held-out single-cell count data."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scvae.data import load_10x_counts
from scvae.distributions import (
    poisson_log_prob,
    negative_binomial_log_prob,
)
from scvae.losses import gaussian_kl_standard_normal
from scvae.models.vae import (
    PoissonVAE,
    NegativeBinomialVAE,
    reparameterize,
)


@torch.no_grad()
def evaluate_test(
    model,
    loader: DataLoader,
    model_type: str,
    device: torch.device,
    mc_samples: int = 3,
) -> dict[str, float]:
    """Estimate the negative ELBO and its components per cell."""
    if mc_samples < 1:
        raise ValueError("mc_samples must be positive")

    model.eval()
    reconstruction_total = 0.0
    kl_total = 0.0
    n_cells = 0

    for counts in loader:
        counts = counts.to(device)

        # The encoder receives log-transformed counts.
        mean, log_std = model.encoder(torch.log1p(counts))

        # The Gaussian KL term has an analytical expression.
        kl = gaussian_kl_standard_normal(mean, log_std)

        # Approximate the expected reconstruction loss by Monte Carlo.
        reconstruction = torch.zeros(counts.shape[0], device=device)

        for _ in range(mc_samples):
            z = reparameterize(mean, log_std)

            if model_type == "negative_binomial":
                log_mean, log_dispersion = model.decoder(z)
                log_prob = negative_binomial_log_prob(
                    counts, log_mean, log_dispersion
                )
            elif model_type == "poisson":
                log_rate = model.decoder(z)
                log_prob = poisson_log_prob(counts, log_rate)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            reconstruction += -log_prob.sum(dim=-1) / mc_samples

        reconstruction_total += reconstruction.sum().item()
        kl_total += kl.sum().item()
        n_cells += counts.shape[0]

    if n_cells == 0:
        raise ValueError("Test split is empty")

    reconstruction_nll = reconstruction_total / n_cells
    kl_mean = kl_total / n_cells

    return {
        "negative_elbo": reconstruction_nll + kl_mean,
        "reconstruction": reconstruction_nll,
        "kl": kl_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a VAE checkpoint on test cells"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mc-samples", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the checkpoint without retraining the model.
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    config = checkpoint["model_config"]

    # Older Poisson checkpoints do not store model_type.
    model_type = checkpoint.get("model_type", "poisson")

    if model_type == "poisson":
        model = PoissonVAE(**config)
    elif model_type == "negative_binomial":
        model = NegativeBinomialVAE(**config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Recover the original dataset and the saved test partition.
    counts = load_10x_counts(Path(checkpoint["data_directory"]))

    if counts.shape[1] != config["n_genes"]:
        raise ValueError("Dataset gene count does not match checkpoint")

    test_indices = checkpoint["test_indices"]

    # Prevent accidental evaluation on training or validation cells.
    used_indices = set(checkpoint["train_indices"])
    used_indices.update(checkpoint["val_indices"])

    if set(test_indices) & used_indices:
        raise ValueError("Test split overlaps with training or validation")

    if not all(0 <= i < counts.shape[0] for i in test_indices):
        raise ValueError("Test split contains invalid cell indices")

    def collate_cells(indices):
        """Keep the full matrix sparse and densify only each batch."""
        return torch.from_numpy(counts[indices].toarray())

    test_loader = DataLoader(
        test_indices,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cells,
    )

    metrics = evaluate_test(
        model, test_loader, model_type, device, args.mc_samples
    )

    print(
        f"Model: {model_type} | "
        f"epoch: {checkpoint['epoch']} | "
        f"test cells: {len(test_indices)}"
    )
    print(f"Test negative ELBO: {metrics['negative_elbo']:.2f}")
    print(f"Test reconstruction NLL: {metrics['reconstruction']:.2f}")
    print(f"Test KL: {metrics['kl']:.2f}")


if __name__ == "__main__":
    main()
