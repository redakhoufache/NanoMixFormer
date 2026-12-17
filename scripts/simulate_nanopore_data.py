"""
Simulates Nanopore reads of a community with Badread under several noise profiles, balanced per
species. Each read is put on the forward strand using the strand Badread reports, and mapping.tsv
records its species, source strain and exact identity to the source sub-sequence.

    python scripts/simulate_nanopore_data.py --config config/zymo_d6306.yaml
    python scripts/simulate_nanopore_data.py --config config/zymo_d6306.yaml --n-train 0 \
        --profiles extreme --test-dir data/simulated/zymo_d6306_test_extreme
"""

import argparse
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment import load_config  # noqa: E402
from fastx import iter_fastq, read_fasta, revcomp  # noqa: E402

READ_LENGTH_MEAN = 1400
MIN_READ_LEN = 500
MAX_LEN_RATIO = 1.5

PROFILES = {
    "low": ("--error_model nanopore2023 --qscore_model nanopore2023 "
            "--identity 95,99,2 --length 1400,200 "
            "--junk_reads 0 --random_reads 0 --chimeras 0 --glitches 0,0,0"),
    "med": ("--error_model nanopore2020 --qscore_model nanopore2020 "
            "--identity 87,95,4 --length 1400,300 "
            "--junk_reads 0 --random_reads 0 --chimeras 0 --glitches 10000,25,25"),
    "high": ("--error_model nanopore2020 --qscore_model nanopore2020 "
             "--identity 75,88,6 --length 1300,400 "
             "--junk_reads 0 --random_reads 0 --chimeras 0 --glitches 5000,50,50"),
    "extreme": ("--error_model nanopore2020 --qscore_model nanopore2020 "
                "--identity 60,70,5 --length 1300,400 "
                "--junk_reads 0 --random_reads 0 --chimeras 0 --glitches 5000,50,50"),
}


def species_files(cfg):
    """(species, fasta) pairs ordered by cluster index."""
    strains_dir = Path(cfg["strains_dir"])
    out = []
    for name in sorted(cfg["taxonomy_to_idx"], key=cfg["taxonomy_to_idx"].get):
        name = name.replace(" ", "_")
        matches = sorted(strains_dir.glob(f"{name}*.fasta"))
        if len(matches) != 1:
            raise ValueError(f"Expected one FASTA for {name} in {strains_dir}, found {len(matches)}")
        out.append((name, matches[0]))
    return out


def run_badread(fasta, ref_len, n_reads, profile, out_fastq, seed):
    quantity = math.ceil(n_reads * READ_LENGTH_MEAN / max(ref_len, 1) * 1.30)
    cmd = ["badread", "simulate", "--reference", str(fasta), "--quantity", f"{quantity}x",
           *profile.split(), "--seed", str(seed)]
    with open(out_fastq, "w") as f:
        res = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
    if res.returncode:
        raise RuntimeError(f"Badread failed for {fasta.name}:\n{res.stderr}")


def parse_reads(fastq, strain_seq, n_target, rng):
    """Forward-oriented (seq, qual, identity) of the valid reads, subsampled to n_target."""
    reads, n_disc = [], 0
    for hdr, seq, qual in iter_fastq(fastq):
        try:
            _, strand, span = hdr.split()[1].split(",")[:3]
            start, end = (int(v) for v in span.split("-"))
        except (IndexError, ValueError):
            n_disc += 1
            continue
        start, end = max(0, min(start, len(strain_seq))), max(0, min(end, len(strain_seq)))
        clean = strain_seq[start:end]
        seq = seq.upper()
        if (len(seq) < MIN_READ_LEN or end <= start or len(clean) < MIN_READ_LEN
                or len(seq) > MAX_LEN_RATIO * len(clean)):
            n_disc += 1
            continue
        if strand.startswith("-"):
            seq, qual = revcomp(seq), qual[::-1]
        dist = Levenshtein.distance(seq, clean)
        reads.append((seq, qual, 100 * (1 - dist / max(len(seq), len(clean)))))
    if len(reads) > n_target:
        reads = rng.sample(reads, n_target)
    return reads, n_disc


def generate_split(name, n_total, seed_base, out_dir, species, tmp, profiles):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed_base)
    strains = {sp: read_fasta(path) for sp, path in species}
    n_per_species = n_total // len(profiles) // len(species)
    counter, n_disc, ident = 0, 0, {p: [] for p in profiles}

    with open(out_dir / "bad.fastq", "w") as fq, open(out_dir / "mapping.tsv", "w") as mp:
        mp.write("read_id\tspecies_idx\tspecies_name\tstrain_id\tscenario\tidentity\n")
        for sc_idx, scenario in enumerate(profiles):
            for sp_idx, (sp, _) in enumerate(species):
                base, rem = divmod(n_per_species, len(strains[sp]))
                for st_idx, (sid, strain_seq) in enumerate(strains[sp].items()):
                    n_target = base + (st_idx < rem)
                    seed = seed_base + sc_idx * 100_000 + sp_idx * 1_000 + st_idx
                    fa, tmp_fq = tmp / f"{sid}.fasta", tmp / f"{sid}__{scenario}.fastq"
                    fa.write_text(f">{sid}\n{strain_seq}\n")
                    run_badread(fa, len(strain_seq), n_target, PROFILES[scenario], tmp_fq, seed)
                    reads, d = parse_reads(tmp_fq, strain_seq, n_target, rng)
                    n_disc += d
                    for seq, qual, identity in reads:
                        rid = f"read_{counter:08d}"
                        fq.write(f"@{rid} species={sp_idx} scenario={scenario}\n{seq}\n+\n{qual}\n")
                        mp.write(f"{rid}\t{sp_idx}\t{sp}\t{sid}\t{scenario}\t{identity:.2f}\n")
                        ident[scenario].append(identity)
                        counter += 1
                    fa.unlink()
                    tmp_fq.unlink()

    print(f"{name}: {counter} reads | {n_disc} discarded | identity "
          + " ".join(f"{p}={sum(v) / max(len(v), 1):.1f}%" for p, v in ident.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-train", type=int, default=300_000, help="0 skips the training set")
    ap.add_argument("--n-test", type=int, default=30_000)
    ap.add_argument("--seed-train", type=int, default=42)
    ap.add_argument("--seed-test", type=int, default=999_000)
    ap.add_argument("--profiles", nargs="+", default=["low", "med", "high"], choices=list(PROFILES))
    ap.add_argument("--test-dir", default=None, help="Defaults to test_dir of the config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    species = species_files(cfg)
    if len(species) != cfg["K"]:
        raise ValueError(f"{len(species)} species found but K={cfg['K']}")

    tmp = Path(f"data/tmp_badread_{cfg['run_name']}_{'_'.join(args.profiles)}")
    tmp.mkdir(parents=True, exist_ok=True)
    if args.n_train:
        generate_split("train", args.n_train, args.seed_train, cfg["train_dir"], species, tmp, args.profiles)
    generate_split("test", args.n_test, args.seed_test, args.test_dir or cfg["test_dir"], species, tmp, args.profiles)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
