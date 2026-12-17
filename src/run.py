import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from blast import BLASTClassifier
from dataset import FastqDataset, CollateKmers, load_targets
from experiment import load_config, training_paths
from nanomixformer import NanoMixFormer
from train import Trainer
from vocab import build_reverse_vocab

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_loaders(cfg, vocab, data_dir):
    dataset = FastqDataset(data_dir)
    targets = load_targets(cfg["species_ref_fasta"], cfg["taxonomy_to_idx"])
    collate = CollateKmers(vocab, cfg["k_mers"], cfg["max_kmer_len"], targets)
    n_val = int(len(dataset) * cfg["val_split"])
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val],
                                    generator=torch.Generator().manual_seed(cfg["seed"]))
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], collate_fn=collate,
              pin_memory=True, persistent_workers=cfg["num_workers"] > 0)
    logger.info(f"Train: {len(train_ds)} reads | Val: {n_val} reads")
    return DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, shuffle=False, **kw)


def main():
    parser = argparse.ArgumentParser(description="Trains NanoMixFormer")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = load_config(args.config)
    model = NanoMixFormer.from_config(cfg)
    train_loader, val_loader = build_loaders(cfg, model.vocab, cfg["train_dir"])
    logger.info(f"Run {cfg['run_name']} | {sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    try:
        blast = BLASTClassifier(Path(cfg["species_ref_fasta"]).with_suffix(""),
                                cfg["blast_perc_identity"], num_threads=cfg["num_workers"])
    except FileNotFoundError as e:
        logger.warning(f"{e}: consensus identity disabled")
        blast = None

    trainer = Trainer(model, train_loader, val_loader, optimizer, cfg, training_paths(cfg),
                      build_reverse_vocab(model.vocab), blast, cfg["device"])
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
