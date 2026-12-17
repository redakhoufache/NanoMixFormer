import csv
import logging

import Levenshtein
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import adjusted_rand_score
from analysis import project, plot_latent
from vocab import detokenize

logger = logging.getLogger(__name__)

LOSSES = ["L_total", "L_recon", "L_kl", "L_taxo", "L_align"]


class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, cfg, paths, reverse_vocab,
                 blast=None, device="cuda"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.cfg = cfg
        self.reverse_vocab = reverse_vocab
        self.blast = blast
        self.device = device
        self.device_type = torch.device(device).type
        self.paths = paths
        self.epoch = 0
        self.global_step = 0
        self.best_val_acc = -1.0

    def _beta(self):
        c = self.cfg
        return c["beta_max"] * min(1.0, (self.global_step % c["beta_cycle_steps"])
                                   / max(c["beta_warmup_steps"], 1))

    def _lambda_taxo(self):
        m, w = self.cfg["lambda_taxo_max"], self.cfg["lambda_taxo_warmup_steps"]
        return min(m, m * self.global_step / w) if w else m

    def _to_device(self, batch):
        return {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()}

    def _step(self, batch):
        out = self.model(batch["x"], batch["qualities"], batch["padding_mask"], batch["targets"].size(1))
        losses = self.model.compute_loss(out, batch["targets"], batch["y_label"],
                                         self._beta(), self._lambda_taxo(), self.cfg.get("lambda_align", 1.0))
        return out, losses

    def _train_epoch(self):
        self.model.train()
        totals = dict.fromkeys(LOSSES, 0.0)
        for batch in self.train_loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.device_type == "cuda"):
                _, losses = self._step(batch)
            self.optimizer.zero_grad()
            losses["L_total"].backward()
            if self.cfg["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
            self.optimizer.step()
            self.global_step += 1
            for c in LOSSES:
                totals[c] += losses[c].item()
            if self.global_step % self.cfg["log_every"] == 0:
                logger.info(f"epoch {self.epoch:03d} | step {self.global_step:06d} | "
                            + " ".join(f"{c}={losses[c].item():.4f}" for c in LOSSES)
                            + f" | beta={self._beta():.4f} lambda={self._lambda_taxo():.4f}")
        return {c: v / len(self.train_loader) for c, v in totals.items()}

    @torch.no_grad()
    def _val_epoch(self):
        self.model.eval()
        total, accs, mu, preds, labels = 0.0, [], [], [], []
        for batch in self.val_loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.device_type == "cuda"):
                out, losses = self._step(batch)
            total += losses["L_total"].item()
            for g, t in zip(out["logits_x"].argmax(-1).cpu(), batch["targets"].cpu()):
                keep = t != 0
                g_seq = detokenize(g[keep].tolist(), self.reverse_vocab)
                t_seq = detokenize(t[keep].tolist(), self.reverse_vocab)
                accs.append(100 * (1 - Levenshtein.distance(g_seq, t_seq) / max(len(g_seq), len(t_seq))))
            mu.append(out["mu_z"].float().cpu())
            preds.append(out["logits_c"].argmax(-1).cpu())
            labels.append(batch["y_label"].cpu())

        preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
        val_loss, acc = total / len(self.val_loader), float(np.mean(accs))
        ari = adjusted_rand_score(labels, preds)
        logger.info(f"epoch {self.epoch:03d} | val L={val_loss:.4f} | identity={acc:.2f}% | ARI={ari:.3f}")

        if self.epoch in self.cfg["epochs_to_plot"]:
            try:
                self._plot(torch.cat(mu).numpy(), preds, labels)
            except Exception as e:
                logger.warning(f"Latent plot failed: {e}")

        cons = None
        if self.blast and self.epoch in self.cfg["epochs_for_blast"]:
            try:
                cons = self._consensus_identity()
            except Exception as e:
                logger.warning(f"BLAST failed: {e}")
        return val_loss, acc, ari, cons

    def _plot(self, z, preds, labels):
        n = self.cfg["plot_max_points"]
        if len(z) > n:
            idx = np.random.default_rng(self.cfg["seed"]).choice(len(z), n, replace=False)
            z, preds, labels = z[idx], preds[idx], labels[idx]
        species = {i: s for s, i in self.cfg["taxonomy_to_idx"].items()}
        proj = project(z, self.cfg["seed"])
        fig = self.paths["figures"]
        plot_latent(proj, preds, {k: "cluster" for k in species},
                    fig / f"latent_clusters_epoch_{self.epoch:03d}.png")
        plot_latent(proj, labels, species, fig / f"latent_taxonomy_epoch_{self.epoch:03d}.png")

    def _consensus_identity(self):
        cons = [self.model.generate_consensus(k, self.reverse_vocab) for k in range(self.model.gmm.K)]
        ident = [h[1] if h else 0.0 for h in self.blast.classify(cons)]
        for k, (s, i) in enumerate(zip(cons, ident)):
            logger.info(f"consensus {k:2d} | len={len(s)} | identity={i:.2f}%")
        return float(np.mean(ident))

    def _save(self, tag):
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "epoch": self.epoch, "global_step": self.global_step,
                    "best_val_acc": self.best_val_acc, "config": self.cfg},
                   self.paths["checkpoints"]
                   / f"nanomixformer-{self.cfg['run_name']}-k{self.cfg['K']}-{tag}.pt")

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epoch, self.global_step = ckpt["epoch"], ckpt["global_step"]
        self.best_val_acc = ckpt["best_val_acc"]
        logger.info(f"Resumed from {path} at epoch {self.epoch}")

    def fit(self):
        mode = "a" if self.epoch else "w"
        with open(self.paths["metrics"] / "training_log.csv", mode, newline="") as f:
            log = csv.writer(f)
            if mode == "w":
                log.writerow(["epoch"] + [f"train_{c}" for c in LOSSES]
                             + ["val_L_total", "val_identity", "val_ARI", "consensus_identity"])
            for epoch in range(self.epoch + 1, self.cfg["max_epochs"] + 1):
                self.epoch = epoch
                train = self._train_epoch()
                row = [epoch] + [f"{train[c]:.4f}" for c in LOSSES]
                if epoch % self.cfg["val_every"] == 0:
                    val_loss, acc, ari, cons = self._val_epoch()
                    row += [f"{val_loss:.4f}", f"{acc:.2f}", f"{ari:.4f}",
                            "" if cons is None else f"{cons:.2f}"]
                    if acc > self.best_val_acc:
                        self.best_val_acc = acc
                        self._save("best")
                    self._save("last")
                log.writerow(row)
                f.flush()
        logger.info("Training finished.")
