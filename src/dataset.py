from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fastx import read_fasta
from vocab import tokenize, kmer_phred


def load_targets(ref_fasta, taxonomy_to_idx):
    """Species consensus sequences, ordered by cluster index."""
    refs = {n.replace("_", " "): s for n, s in read_fasta(ref_fasta).items()}
    return [refs[name] for name in sorted(taxonomy_to_idx, key=taxonomy_to_idx.get)]


class FastqDataset(Dataset):
    """
    Reads from `data_dir/bad.fastq` are loaded from disk when needed, not all at once.
    During training, each read is paired with its species index from `mapping.tsv`.
    """
    def __init__(self, data_dir, labelled=True):
        self.path = Path(data_dir) if Path(data_dir).is_file() else Path(data_dir) / "bad.fastq"
        self.read_ids, offsets, lengths, pos = [], [], [], 0
        with open(self.path, "rb") as f:
            for i, line in enumerate(f):
                if i % 4 == 0:
                    if not line.startswith(b"@"):
                        raise ValueError(f"Malformed FASTQ at byte {pos} in {self.path}")
                    self.read_ids.append(line[1:].split()[0].decode())
                    offsets.append(pos)
                elif i % 4 == 1:
                    lengths.append(len(line.rstrip()))
                pos += len(line)
        self.offsets = np.array(offsets, dtype=np.int64)
        self.lengths = np.array(lengths)

        if labelled:
            row = {r: i for i, r in enumerate(self.read_ids)}
            with open(Path(data_dir) / "mapping.tsv") as f:
                col = f.readline().rstrip("\n").split("\t").index("species_idx")
                pairs = [(row[p[0]], int(p[col]))
                         for p in (l.rstrip("\n").split("\t") for l in f if l.strip()) if p[0] in row]
            self.rows = np.array([p[0] for p in pairs])
            self.labels = np.array([p[1] for p in pairs])
        else:
            self.rows = np.arange(len(self.read_ids))
            self.labels = np.full(len(self.read_ids), -1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        with open(self.path, "rb") as f:
            f.seek(int(self.offsets[self.rows[idx]]))
            f.readline()
            seq = f.readline().strip().decode().upper()
            f.readline()
            qual = np.frombuffer(f.readline().strip(), dtype=np.uint8).astype(np.int64) - 33
        return {"bad_seq": seq, "bad_qual": qual, "y_label": int(self.labels[idx])}

    def length_sorted_order(self):
        return np.argsort(self.lengths[self.rows], kind="stable").tolist()


def pad(seqs, T):
    return torch.tensor([s + [0] * (T - len(s)) for s in seqs])


class CollateKmers:
    """
    Runtime k-mer tokenization. Targets, when given, are tokenized once, picked by species index and
    padded to the longest species, so the decoder length never depends on the species.
    """

    def __init__(self, vocab, k, max_len, targets=None):
        self.vocab, self.k, self.max_len = vocab, k, max_len
        self.targets = None if targets is None else [tokenize(t, vocab, k, max_len) for t in targets]
        self.t_len = None if targets is None else max(map(len, self.targets))

    def __call__(self, batch):
        x = [tokenize(b["bad_seq"], self.vocab, self.k, self.max_len) for b in batch]
        q = [kmer_phred(b["bad_qual"], self.k, len(s)) for b, s in zip(batch, x)]
        y = [b["y_label"] for b in batch]
        t = [self.targets[i] for i in y] if self.targets is not None else []
        T = max(map(len, x))
        out = {"x": pad(x, T), "qualities": pad(q, T),
               "padding_mask": torch.tensor([[False] * len(s) + [True] * (T - len(s)) for s in x]),
               "y_label": torch.tensor(y)}
        if t:
            out["targets"] = pad(t, self.t_len)
        return out
