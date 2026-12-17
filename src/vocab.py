import itertools
import numpy as np

PHRED_ERR = 10.0 ** (-np.arange(94) / 10.0)


def build_vocab(k):
    # <SOS> is unused but kept: removing it would shift every k-mer id of the trained checkpoints.
    kmers = ["".join(p) for p in itertools.product("ACGT", repeat=k)]
    return {t: i for i, t in enumerate(["<PAD>", "<UNK>", "<SOS>"] + kmers)}


def build_reverse_vocab(vocab):
    return {i: t for t, i in vocab.items()}


def tokenize(seq, vocab, k, max_len):
    n = min(len(seq) - k + 1, max_len * k)
    return [vocab.get(seq[i:i + k], vocab["<UNK>"]) for i in range(0, n, k)]


def kmer_phred(qual, k, n):
    """Phred score of each of the first n k-mers, from the probability that all k bases are correct."""
    idx = np.arange(n)[:, None] * k + np.arange(k)
    err = 1.0 - np.prod(1.0 - PHRED_ERR[qual[idx]], axis=1)
    return np.rint(-10.0 * np.log10(np.maximum(err, 1e-10))).astype(int).tolist()


def detokenize(tokens, reverse_vocab):
    return "".join(reverse_vocab[t] for t in tokens if t > 2)
