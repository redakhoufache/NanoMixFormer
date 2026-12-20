# NanoMixFormer

![NanoMixFormer architecture](figures/architecture.png)

NanoMixFormer clusters full-length 16S rRNA Nanopore reads, generates one corrected sequence per cluster and identifies it with a single BLAST search. Pretrained models are provided for two mock communities, and the architecture can be trained on any new community.

## Installation

```bash
git clone https://github.com/redakhoufache/NanoMixFormer.git
cd NanoMixFormer
conda create -y -n nanomix python=3.9 && conda activate nanomix
./setup_env.sh
```

On a machine without GPU:

```bash
CUDA_INDEX=https://download.pytorch.org/whl/cpu ./setup_env.sh
```

`setup_env.sh` installs the system tools (BLAST+, MAFFT, VSEARCH), PyTorch 2.1 and `requirements.txt`, which includes Badread. Everything below runs from the repository root in the `nanomix` environment.

## Pipeline

A community is defined by one FASTA per species holding the 16S copies of its strains, in `data/reference/mock_community/<community>/`.

### 1. Species consensus

```bash
python scripts/build_species_consensus.py --community <community>
```

Aligns the copies of each species with MAFFT and keeps the majority base of each column. It writes `data/reference/consensus/<community>/species_ref.fasta` and its BLAST database, then prints `K`, `taxonomy_to_idx` and `species_lengths`.

Create `config/<community>.yaml` from this output, following `config/zymo_d6306.yaml`.

### 2. Simulated reads

```bash
python scripts/simulate_nanopore_data.py --config config/<community>.yaml --n-train 300000 --n-test 30000
```

Badread simulates reads under three noise profiles (low, med, high), balanced over species and over the 16S copies of each species. Each read is written on the forward strand. `bad.fastq` and `mapping.tsv` (species, strain and identity of each read) are written to `train_dir` and `test_dir`.

`--n-train` and `--n-test` must be at least 3 x K x the largest number of 16S copies of a species, otherwise Badread receives a null quantity and fails.

### 3. Training

```bash
bash run_train.sh config/<community>.yaml
```

Checkpoints are written to `checkpoints/<community>/nanomixformer-<community>-k<K>-{best,last}.pt`, and logs and latent projections to `results/<community>/training/`. To resume, set `RESUME=<checkpoint>`. Training uses `device` from the config (`cuda` by default, `cpu` otherwise).

### 4. Inference

```python
from nanomixformer import NanoMixFormer

model = NanoMixFormer.from_pretrained("<community>")
read_ids, probs, z = model.predict("path/to/reads")
sequences = model.consensus()
taxa = model.taxonomy()
```

Run it with `PYTHONPATH=src python script.py`. The reads are read from `path/to/reads/bad.fastq`.

- `probs` has shape `[N, K]`, the soft assignment of each read to the K clusters. `probs.argmax(1)` gives the cluster of each read and `probs.mean(0)` the relative abundance of each cluster.
- `z` has shape `[N, latent_dim]`, the latent mean of each read.
- `sequences` holds one generated sequence per cluster.
- `taxa` holds the BLAST taxonomy and identity of each cluster.

`from_pretrained("<name>")` loads `config/<name>.yaml` and `pretrained/<name>/nanomixformer-<name>-k<K>.pt`. To use a model trained in step 3, copy its checkpoint to that path.

## Example

Two pretrained models are provided:

| Community | Name | K |
|---|---|---|
| MOCK1: ZymoBIOMICS D6306 | `zymo_d6306` | 8 |
| MOCK2: BEI HM-276D | `bei_hm276d` | 20 |

The consensus sequences of both communities are already in `data/reference/consensus/`, so step 1 is not needed. Step 2 generates one small balanced dataset per community:

```bash
python scripts/simulate_nanopore_data.py --config config/zymo_d6306.yaml --n-train 0 --n-test 1200 --test-dir results/mock1
python scripts/simulate_nanopore_data.py --config config/bei_hm276d.yaml --n-train 0 --n-test 3000 --test-dir results/mock2
```

Each dataset has 150 reads per species: 1,200 reads for MOCK1 and 3,000 reads for MOCK2.

Step 4 applies the pretrained models. Save the following as `example.py` and run it with `PYTHONPATH=src python example.py`:

```python
from nanomixformer import NanoMixFormer

mock1 = NanoMixFormer.from_pretrained("zymo_d6306")
read_ids, probs, z = mock1.predict("results/mock1")
taxa = mock1.taxonomy()

mock2 = NanoMixFormer.from_pretrained("bei_hm276d")
read_ids, probs, z = mock2.predict("results/mock2")
taxa = mock2.taxonomy()
```

## Results

Scores and latent figure of each example dataset, with the definitions of the paper. The reference of each read is its simulated species.

```bash
python scripts/evaluate.py --name zymo_d6306 --data results/mock1
python scripts/evaluate.py --name bei_hm276d --data results/mock2
```

| | Precision | Recall | F1 | MAE | RMSE | ARI | NMI | ACC |
|---|---|---|---|---|---|---|---|---|
| MOCK1 | 0.988 | 0.988 | 0.988 | 0.108 | 0.126 | 0.972 | 0.965 | 0.988 |
| MOCK2 | 0.995 | 0.995 | 0.995 | 0.034 | 0.057 | 0.990 | 0.992 | 0.995 |

MAE and RMSE are in percentage points.

The pretrained models ship with a small BLAST database restricted to the species of each community, so that the example runs without an external download. In the paper, the representative sequences are instead labelled against the default database of Emu (49,243 16S rRNA sequences from 17,556 species), the same database given to the other methods.

t-SNE of the latent means `z`, colored by the BLAST taxonomy of the cluster of each read:

![MOCK1 latent space](figures/mock1_latent.png)

![MOCK2 latent space](figures/mock2_latent.png)
