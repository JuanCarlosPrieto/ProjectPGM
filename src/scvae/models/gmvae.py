"""Count models for the paper experiments, including exact enumeration of q(y|x)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from scvae import distributions as dist
from scvae.models.vae import reparameterize

# Base count law and optional low-count extension.
LIKELIHOODS = {
    "p": ("p", None),
    "cp": ("cp", None),
    "nb": ("nb", None),
    "zip": ("p", "zi"),
    "zinb": ("nb", "zi"),
    "pcp": ("p", "pc"),
    "pccp": ("cp", "pc"),
    "pcnb": ("nb", "pc"),
}


def network(input_dim, widths):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.ReLU()])
        input_dim = width
    return nn.Sequential(*layers), input_dim


class CountDecoder(nn.Module):
    def __init__(self, latent, hidden, genes, likelihood, reference=False):
        super().__init__()
        self.reference = reference
        self.base, self.extension = LIKELIHOODS[likelihood]
        self.hidden, width = network(latent, hidden)
        self.location = nn.Linear(width, genes)
        if self.base == "nb":
            self.dispersion = nn.Linear(width, genes)
        if self.extension:
            self.gate = nn.Linear(width, genes * (5 if self.extension == "pc" else 1))

    def forward(self, z, counts):
        h = self.hidden(z)
        loc = self.location(h)
        target = (counts - 4).clamp_min(0) if self.extension == "pc" else counts
        if self.base == "cp":
            log_prob = dist.constrained_poisson_log_prob(target, loc, counts.sum(-1))
        elif self.base == "nb":
            if self.reference:
                # The original models log(r) and logit(p); mean = r*p/(1-p).
                log_r = self.dispersion(h).clamp(-10, 10)
                log_mean = log_r + loc.clamp(-15, 15)
            else:
                log_r = self.dispersion(h).clamp(-12, 12)
                log_mean = loc.clamp(-15, 15)
            log_prob = dist.negative_binomial_log_prob(target, log_mean, log_r)
        else:
            log_prob = dist.poisson_log_prob(
                target, loc.clamp(-10, 10) if self.reference else loc.clamp(-15, 15)
            )
        if self.extension == "pc":
            logits = self.gate(h).reshape(*counts.shape, 5)
            log_prob = dist.piecewise_log_prob(counts, logits, log_prob)
        elif self.extension == "zi":
            log_prob = dist._zero_inflated_log_prob(counts, log_prob, self.gate(h))
        return log_prob.sum(-1)


class CountModel(nn.Module):
    """Use one component for VAE or FA, and a uniform learned Gaussian mixture for GMVAE."""

    def __init__(
        self,
        genes,
        hidden,
        latent,
        likelihood,
        components=1,
        linear_decoder=False,
        reference=False,
    ):
        super().__init__()
        self.components = components
        self.decoder = CountDecoder(
            latent, [] if linear_decoder else hidden[::-1], genes, likelihood, reference
        )
        if components > 1:
            self.class_encoder, width = network(genes, hidden)
            self.class_head = nn.Linear(width, components)
            self.prior_mean = nn.Parameter(torch.randn(components, latent) * 0.1)
            self.prior_scale = nn.Parameter(torch.zeros(components, latent))
        # Splitting the first affine map avoids repeating the raw count matrix K times.
        self.input = nn.Linear(genes, hidden[0])
        if components > 1:
            self.class_offset = nn.Embedding(components, hidden[0])
        rest, width = network(hidden[0], hidden[1:])
        self.encoder = nn.Sequential(nn.BatchNorm1d(hidden[0]), nn.ReLU(), rest)
        self.posterior = nn.Linear(width, 2 * latent)

    def forward(self, counts):
        mixture = self.components > 1
        features = self.input(counts)
        if mixture:
            log_q = self.class_head(self.class_encoder(counts)).log_softmax(-1)
        else:
            log_q = counts.new_zeros((len(counts), 1))
        q = log_q.exp()
        kl = (q * (log_q + math.log(self.components))).sum(-1)
        reconstruction = counts.new_zeros(len(counts))
        embedding = 0
        for k in range(self.components):
            h = features + self.class_offset.weight[k] if mixture else features
            mean, log_std = self.posterior(self.encoder(h)).chunk(2, -1)
            log_std = log_std.clamp(-10, 8)
            prior_mean = self.prior_mean[k] if mixture else 0
            prior_log_std = F.softplus(self.prior_scale[k]).log() if mixture else 0
            delta = log_std - prior_log_std
            scaled_mean = (mean - prior_mean) / (prior_log_std.exp() if mixture else 1)
            gaussian_kl = 0.5 * (scaled_mean.square() + (2 * delta).expm1() - 2 * delta)
            kl = kl + q[:, k] * gaussian_kl.sum(-1)
            z = reparameterize(mean, log_std)
            reconstruction = reconstruction + q[:, k] * self.decoder(z, counts)
            embedding = embedding + q[:, k, None] * mean
        return reconstruction, kl, embedding, q
