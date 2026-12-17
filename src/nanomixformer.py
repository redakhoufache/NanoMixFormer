from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from blast import BLASTClassifier
from dataset import CollateKmers, FastqDataset
from decoder import Decoder
from encoder import TransformerEncoder
from experiment import load_config
from gmm_prior import GMMPrior
from vocab import build_vocab, build_reverse_vocab, detokenize


class NanoMixFormer(nn.Module):
    def __init__(self, encoder, gmm, decoder, cluster_lengths):
        super().__init__()
        self.encoder = encoder
        self.gmm = gmm
        self.decoder = decoder
        self.register_buffer("cluster_lengths", torch.as_tensor(cluster_lengths, dtype=torch.long))

    @classmethod
    def from_config(cls, cfg):
        vocab = build_vocab(cfg["k_mers"])
        order = sorted(cfg["taxonomy_to_idx"], key=cfg["taxonomy_to_idx"].get)
        lengths = [cfg["species_lengths"][s] // cfg["k_mers"] for s in order]
        common = dict(d_model=cfg["d_model"], nhead=cfg["nhead"], num_layers=cfg["num_layers"],
                      dim_feedforward=cfg["dim_feedforward"], dropout=cfg["dropout"],
                      max_seq_len=cfg["max_kmer_len"])
        encoder = TransformerEncoder(len(vocab), latent_dim=cfg["latent_dim"], K=cfg["K"],
                                     quality_bias=cfg["quality_bias"], rc_augment=cfg["rc_augment"],
                                     k=cfg["k_mers"], **common)
        decoder = Decoder(len(vocab), latent_dim=cfg["latent_dim"], **common)
        model = cls(encoder, GMMPrior(cfg["K"], cfg["latent_dim"]), decoder, lengths)
        model.cfg, model.vocab = cfg, vocab
        return model

    @classmethod
    def from_pretrained(cls, name, root="."):
        cfg = load_config(Path(root) / "config" / f"{name}.yaml")
        model = cls.from_config(cfg)
        path = Path(root) / "pretrained" / name / f"nanomixformer-{name}-k{cfg['K']}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu")["model"])
        return model.eval()

    def forward(self, x, qualities, padding_mask, length):
        mu_z, log_var_z, logits_c = self.encoder(x, qualities, padding_mask)
        z = mu_z
        if self.training:
            z = mu_z + torch.randn_like(mu_z) * torch.exp(0.5 * log_var_z.clamp(-10, 10))
        return {"logits_x": self.decoder(z, length), "mu_z": mu_z,
                "log_var_z": log_var_z, "logits_c": logits_c}

    def compute_loss(self, out, targets, y_label, beta, lambda_taxo, lambda_align=1.0):
        logits = out["logits_x"]
        L_recon = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                  ignore_index=0)
        L_kl = self.gmm.kl_divergence(out["mu_z"], out["log_var_z"], out["logits_c"])
        L_taxo = F.cross_entropy(out["logits_c"], y_label)
        log_gamma = self.gmm.log_responsibilities(out["mu_z"])
        L_align = F.nll_loss(log_gamma - log_gamma.logsumexp(-1, keepdim=True), y_label)
        return {"L_total": L_recon + beta * L_kl + lambda_taxo * L_taxo + lambda_align * L_align,
                "L_recon": L_recon, "L_kl": L_kl, "L_taxo": L_taxo, "L_align": L_align}

    @torch.no_grad()
    def generate_consensus(self, k, reverse_vocab):
        """Decodes the centroid of cluster k at the training length, then keeps its species length."""
        logits = self.decoder(self.gmm.mu_k[k:k + 1], int(self.cluster_lengths.max()))
        return detokenize(logits[0, :int(self.cluster_lengths[k])].argmax(-1).tolist(), reverse_vocab)

    @torch.no_grad()
    def consensus(self):
        """One generated sequence per cluster."""
        self.eval()
        reverse_vocab = build_reverse_vocab(self.vocab)
        return [self.generate_consensus(k, reverse_vocab) for k in range(self.gmm.K)]

    @torch.no_grad()
    def taxonomy(self):
        """(taxonomy, percent identity) of the BLAST hit of each cluster sequence, None without a hit."""
        db = Path(self.cfg["species_ref_fasta"]).with_suffix("")
        blast = BLASTClassifier(db, self.cfg["blast_perc_identity"], num_threads=self.cfg["num_workers"])
        return blast.classify(self.consensus())

    @torch.no_grad()
    def predict(self, reads_dir, batch_size=256):
        """Read ids, cluster probabilities [n_reads, K] and latent means [n_reads, latent_dim] of reads_dir/bad.fastq."""
        self.eval()
        device = next(self.parameters()).device
        dataset = FastqDataset(reads_dir, labelled=False)
        order = dataset.length_sorted_order()
        batches = [order[i:i + batch_size] for i in range(0, len(dataset), batch_size)]
        collate = CollateKmers(self.vocab, self.cfg["k_mers"], self.cfg["max_kmer_len"])
        loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collate,
                            num_workers=self.cfg["num_workers"])
        probs = torch.empty(len(dataset), self.cfg["K"])
        z = torch.empty(len(dataset), self.cfg["latent_dim"])
        for idx, batch in zip(batches, loader):
            mu, _, logits = self.encoder(*(batch[key].to(device) for key in ("x", "qualities", "padding_mask")))
            probs[idx] = logits.float().softmax(-1).cpu()
            z[idx] = mu.float().cpu()
        return dataset.read_ids, probs.numpy(), z.numpy()
