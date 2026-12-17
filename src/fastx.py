COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq):
    return seq.translate(COMP)[::-1]


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        elif name:
            seqs[name].append(line.upper())
    return {n: "".join(s) for n, s in seqs.items()}


def iter_fastq(path):
    """(header, sequence, quality) of each 4-line record; the header keeps its leading '@'."""
    with open(path) as f:
        while True:
            hdr = f.readline()
            if not hdr:
                return
            seq, _, qual = f.readline().strip(), f.readline(), f.readline().strip()
            yield hdr.rstrip("\n"), seq, qual


def fastq_to_fasta(src, dst):
    n = 0
    with open(dst, "w") as f:
        for hdr, seq, _ in iter_fastq(src):
            f.write(f">{hdr[1:].split()[0]}\n{seq}\n")
            n += 1
    return n
