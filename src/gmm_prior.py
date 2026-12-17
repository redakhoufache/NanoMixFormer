import torch
import torch.nn as nn


class GMMPrior(nn.Module):
    """Learned Gaussian mixture prior p(z, c). log_var is log(sigma^2)."""

    def __init__(self, K, latent_dim):
        super().__init__()
        self.K = K
        self.mu_k = nn.Parameter(torch.randn(K, latent_dim) * 0.1)
        self.log_var_k = nn.Parameter(torch.zeros(K, latent_dim))
        self.pi_logits = nn.Parameter(torch.zeros(K))

    def log_responsibilities(self, mu_z):
        """Unnormalised log pi_k + log N(mu_z; mu_k, sigma_k^2), shape [B, K]."""
        diff = mu_z.unsqueeze(1) - self.mu_k
        log_N = -0.5 * (self.log_var_k + diff.pow(2) / torch.exp(self.log_var_k)).sum(-1)
        return torch.log_softmax(self.pi_logits, dim=0) + log_N

    def kl_divergence(self, mu_z, log_var_z, logits_c):
        """E_q(c|x)[KL(q(z|x) || p(z|c))] + KL(q(c|x) || p(c)), averaged over the batch."""
        probs = torch.softmax(logits_c, dim=-1)
        mu, lv = mu_z.unsqueeze(1), log_var_z.unsqueeze(1)
        kl_gauss = 0.5 * (self.log_var_k - lv
                          + (torch.exp(lv) + (mu - self.mu_k).pow(2)) / torch.exp(self.log_var_k)
                          - 1.0).sum(-1)
        log_pi = torch.log(torch.softmax(self.pi_logits, dim=0) + 1e-10)
        kl_cat = (probs * (torch.log(probs + 1e-10) - log_pi)).sum(-1)
        return ((probs * kl_gauss).sum(-1) + kl_cat).mean()
