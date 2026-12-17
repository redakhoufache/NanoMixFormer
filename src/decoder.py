import torch
import torch.nn as nn

from modules import RotaryPositionalEmbedding, TransformerLayer


class Decoder(nn.Module):
    """
    Non-autoregressive decoder: one learned query per position, with z added to every position.
    Always called with the same length T (the longest species), so T carries no information.
    """

    def __init__(self, vocab_size, latent_dim, d_model, nhead, num_layers, dim_feedforward,
                 dropout, max_seq_len):
        super().__init__()
        self.pos_query = nn.Embedding(max_seq_len, d_model)
        self.rope = RotaryPositionalEmbedding(d_model // nhead, max_seq_len)
        self.z_to_emb = nn.Linear(latent_dim, d_model)
        nn.init.zeros_(self.z_to_emb.bias)
        nn.init.normal_(self.z_to_emb.weight, std=0.02)
        self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, dim_feedforward, dropout)
                                     for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_vocab = nn.Linear(d_model, vocab_size)

    def forward(self, z, T):
        x = self.pos_query(torch.arange(T, device=z.device)) + self.z_to_emb(z).unsqueeze(1)
        cos, sin = self.rope(T)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.fc_vocab(self.final_norm(x))
