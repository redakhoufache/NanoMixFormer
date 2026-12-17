import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis import plot_latent, project  # noqa: E402
from nanomixformer import NanoMixFormer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="Pretrained model, e.g. zymo_d6306")
ap.add_argument("--data", required=True, help="Directory holding bad.fastq and mapping.tsv")
ap.add_argument("--title", required=True, help="Figure title and file name, e.g. MOCK1")
args = ap.parse_args()

start = time.perf_counter()
model = NanoMixFormer.from_pretrained(args.name)
read_ids, probs, z = model.predict(args.data)
taxa = [h[0] if h else "Unassigned" for h in model.taxonomy()]
runtime = time.perf_counter() - start

truth = pd.read_csv(f"{args.data}/mapping.tsv", sep="\t", index_col="read_id").loc[read_ids]
truth_species = truth.species_name.str.replace("_", " ")
species = list(model.cfg["taxonomy_to_idx"])
cluster = probs.argmax(1)

predicted = np.array(taxa)[cluster]
correct = predicted == truth_species.values
precision, recall = correct.sum() / (predicted != "Unassigned").sum(), correct.mean()

expected = 100 * truth_species.value_counts(normalize=True).reindex(species, fill_value=0)
estimated = 100 * pd.Series(probs.mean(0), index=taxa).groupby(level=0).sum().reindex(species, fill_value=0)
expected["others"], estimated["others"] = 0.0, 100 - estimated.sum()
error = estimated - expected

table = pd.crosstab(cluster, truth.species_idx).values
rows, cols = linear_sum_assignment(-table)

print(pd.Series({"precision": precision, "recall": recall, "F1": 2 * precision * recall / (precision + recall),
                 "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
                 "ARI": adjusted_rand_score(truth.species_idx, cluster),
                 "NMI": normalized_mutual_info_score(truth.species_idx, cluster),
                 "ACC": table[rows, cols].sum() / len(cluster),
                 "runtime_s": runtime}).round(4))
plot_latent(project(z), cluster, dict(enumerate(taxa)), f"figures/{args.title.lower()}_latent.png", args.title)
