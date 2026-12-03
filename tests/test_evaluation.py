
import torch
from torch.utils.data import DataLoader

from scvae.evaluation import evaluate_test
from scvae.models.vae import PoissonVAE, NegativeBinomialVAE


def test_evaluate_test():
    torch.manual_seed(42)

    counts = torch.poisson(torch.full((8, 20), 2.0))
    loader = DataLoader(counts, batch_size=4)

    models = {
        "poisson": PoissonVAE(20, 16, 2),
        "negative_binomial": NegativeBinomialVAE(20, 16, 2),
    }

    for model_type, model in models.items():
        metrics = evaluate_test(
            model,
            loader,
            model_type,
            device=torch.device("cpu"),
            mc_samples=2,
        )

        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

        assert abs(
            metrics["negative_elbo"]
            - metrics["reconstruction"]
            - metrics["kl"]
        ) < 1e-5
