import numpy as np
import pytest
import torch

from scvae.distributions import (
    constrained_poisson_log_prob,
    negative_binomial_log_prob,
    piecewise_categorical_negative_binomial_log_prob,
)
from scvae.models.gmvae import LIKELIHOODS, CountModel
from scvae.replicate import batches


def test_piecewise_nb_normalises_and_switches_at_four():
    x = torch.arange(80, dtype=torch.float64).reshape(-1, 1)
    logits = torch.zeros((len(x), 1, 5), dtype=x.dtype)
    theta = torch.zeros_like(x)
    ll = piecewise_categorical_negative_binomial_log_prob(x, logits, theta, theta)
    torch.testing.assert_close(ll.exp().sum(), x.new_tensor(1))
    torch.testing.assert_close(ll[:4].exp(), torch.full_like(x[:4], 0.2))
    torch.testing.assert_close(
        ll[4:], negative_binomial_log_prob(x[4:] - 4, theta[4:], theta[4:]) - np.log(5)
    )


def test_zero_depth_and_singleton_remainder():
    logits = torch.zeros((2, 4), requires_grad=True)
    scores = constrained_poisson_log_prob(
        torch.zeros_like(logits), logits, torch.zeros(2)
    )
    scores.sum().backward()
    assert (scores == 0).all() and torch.isfinite(logits.grad).all()
    assert min(map(len, batches(np.arange(3), 2))) >= 2


@pytest.mark.parametrize("law", LIKELIHOODS)
@pytest.mark.parametrize("family", ["vae", "fa", "gmvae"])
def test_objective_updates_decoder_and_encoder(law, family):
    torch.manual_seed(42)
    model = CountModel(
        6, [8, 8], 3, law, 3 if family == "gmvae" else 1, family == "fa", True
    )
    x = torch.randint(0, 9, (5, 6)).float()
    rec, kl, z, q = model(x)
    assert z.shape == (5, 3)
    torch.testing.assert_close(q.sum(-1), torch.ones(5))
    assert (kl >= -1e-5).all()
    (kl - rec).mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
