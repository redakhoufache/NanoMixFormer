import torch
import torch.nn as nn

from modules import RotaryPositionalEmbedding, TransformerLayer
from vocab import build_vocab


def reverse_complement(x, q, padding_mask, comp):
    """Reverse complement of k-mer token ids: token order reversed, each k-mer complemented, padding kept at the end."""
    L = (~padding_mask).sum(1, keepdim=True)
    pos = torch.arange(x.size(1), device=x.device)
    idx = torch.where(pos < L, L - 1 - pos, pos)
    return comp[x.gather(1, idx)], q.gather(1, idx)


class TransformerEncoder(nn.Module):
    """
    quality_bias: attention to each k-mer is biased by log p, p the probability that the k-mer is correct.
    rc_augment: in training, each read is replaced by its reverse complement with probability 0.5.
    """

    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward,
                 latent_dim, K, max_seq_len, dropout, quality_bias=True, rc_augment=False, k=1):
        super().__init__()
        self.quality_bias = quality_bias
        self.rc_augment = rc_augment
        rc = str.maketrans("ACGT", "TGCA")
        vocab = build_vocab(k)
        comp = [vocab[t.translate(rc)[::-1]] if i > 2 else i for t, i in vocab.items()]
        self.register_buffer("comp", torch.tensor(comp), persistent=False)
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.rope = RotaryPositionalEmbedding(d_model // nhead, max_seq_len)
        self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, dim_feedforward, dropout)
                                     for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_log_sigma = nn.Linear(d_model, latent_dim)
        self.fc_c = nn.Linear(d_model, K)

    def forward(self, x, qualities, padding_mask):
        if self.rc_augment and self.training:
            x_rc, q_rc = reverse_complement(x, qualities, padding_mask, self.comp)
            flip = torch.rand(x.size(0), 1, device=x.device) < 0.5
            x, qualities = torch.where(flip, x_rc, x), torch.where(flip, q_rc, qualities)

        if self.quality_bias:
            p = 1 - 10 ** (-qualities.float() / 10)
            mask = p.clamp(min=1e-4).log().masked_fill(padding_mask, float("-inf"))[:, None, None, :]
        else:
            mask = ~padding_mask[:, None, None, :]

        h = self.token_emb(x)
        cos, sin = self.rope(x.size(1))
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        h = self.final_norm(h)

        w = (~padding_mask).unsqueeze(-1).float()
        h = (h * w).sum(1) / w.sum(1).clamp(min=1e-9)
        return self.fc_mu(h), self.fc_log_sigma(h), self.fc_c(h)