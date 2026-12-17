"""
One reference sequence per species from its 16S rRNA gene copies.

The rrn copies of a genome differ by a few bases and sometimes by short indels, so they are aligned
with MAFFT first; the majority character of each column is kept and gap-majority columns dropped.

    data/reference/mock_community/<community>/   input, one FASTA per species
    data/reference/consensus/<community>/        species_ref.fasta + BLAST db

    python scripts/build_species_consensus.py --community bei_hm276d
"""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastx import read_fasta  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--community", required=True, help="e.g. zymo_d6306")
ap.add_argument("--mafft", default="mafft")
ap.add_argument("--makeblastdb", default="makeblastdb")
args = ap.parse_args()

strains_dir = Path("data/reference/mock_community") / args.community
out_dir = Path("data/reference/consensus") / args.community
if not strains_dir.is_dir():
    raise FileNotFoundError(f"No such community: {strains_dir}")
out_dir.mkdir(parents=True, exist_ok=True)

def column_consensus(col):
    top = Counter(col).most_common(1)[0][0]
    acgt = Counter(b for b in col if b in "ACGT")
    return top if top == "-" or not acgt else acgt.most_common(1)[0][0]


records = []
print(f"{'species':<32} {'copies':>7} {'aln':>6} {'consensus':>10} {'identity':>9}")
for path in sorted(strains_dir.glob("*.fasta")):
    species = path.stem.split("_16S")[0]
    aln_path = out_dir / f"{species}.aln"
    with open(aln_path, "w") as f:
        subprocess.run([args.mafft, "--auto", "--quiet", str(path)], stdout=f, check=True)
    aligned = list(read_fasta(aln_path).values())
    aln_path.unlink()

    cons_aln = "".join(column_consensus(col) for col in zip(*aligned))
    cols = [i for i, c in enumerate(cons_aln) if c != "-"]
    mean_id = sum(100 * sum(s[i] == cons_aln[i] for i in cols) / len(cols) for s in aligned) / len(aligned)
    cons = cons_aln.replace("-", "")
    records.append((species, cons))
    print(f"{species:<32} {len(aligned):>7} {len(cons_aln):>6} {len(cons):>10} {mean_id:>8.2f}%"
          + ("  copies diverge" if mean_id < 98 else ""))

ref_path = out_dir / "species_ref.fasta"
with open(ref_path, "w") as f:
    f.writelines(f">{species}\n{seq}\n" for species, seq in records)
subprocess.run([args.makeblastdb, "-in", str(ref_path), "-dbtype", "nucl",
                "-out", str(out_dir / "species_ref")], check=True, capture_output=True)

print(f"\nWritten {ref_path} and its BLAST db. For config/{args.community}.yaml:\n")
print(f"K: {len(records)}\n\ntaxonomy_to_idx:")
for i, (species, _) in enumerate(records):
    print(f'  "{species.replace("_", " ")}": {i}')
print("\nspecies_lengths:")
for species, seq in records:
    print(f'  "{species.replace("_", " ")}": {len(seq)}')
