import subprocess
from pathlib import Path


def species_name(title):
    """'Genus species' from a SILVA title or a species_ref header such as 'Escherichia_coli'."""
    return " ".join(title.split(";")[-1].replace("_", " ").split()[:2])


class BLASTClassifier:
    """Best BLAST hit of each consensus sequence against a reference database."""

    def __init__(self, db_path, perc_identity=90.0, evalue=1e-10, num_threads=4, blast_bin="blastn"):
        db = Path(db_path)
        if not any(db.parent.glob(db.name + ".*")):
            raise FileNotFoundError(f"BLAST database not found: {db}")
        self.cmd = [blast_bin, "-db", str(db), "-outfmt", "6 qseqid pident bitscore stitle",
                    "-perc_identity", str(perc_identity), "-evalue", str(evalue),
                    "-max_target_seqs", "5", "-max_hsps", "1", "-num_threads", str(num_threads)]

    def classify(self, seqs):
        """(taxonomy, pident) of the best-scoring hit of each sequence, None without a hit."""
        query = "".join(f">{i}\n{s}\n" for i, s in enumerate(seqs) if s)
        if not query:
            return [None] * len(seqs)
        out = subprocess.run(self.cmd, input=query, capture_output=True, text=True, check=True).stdout
        best = {}
        for line in out.splitlines():
            q, pident, bits, title = line.split("\t", 3)
            q, bits = int(q), float(bits)
            if q not in best or bits > best[q][0]:
                best[q] = (bits, species_name(title), float(pident))
        return [best[i][1:] if i in best else None for i in range(len(seqs))]
