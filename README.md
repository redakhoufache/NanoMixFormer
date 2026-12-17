# NanoMixFormer

![NanoMixFormer architecture](figures/architecture.png)

This repository contains the code of NanoMixFormer, an end-to-end transformer-based variational autoencoder for long-read 16S rRNA nanopore classification and abundance estimation. It clusters the reads, generates one corrected sequence per cluster and identifies it with a single BLAST search. Pretrained models are provided for two mock communities, and the architecture can be trained on any new community.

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

`setup_env.sh` installs the system tools (BLAST+, MAFFT), PyTorch 2.1 and `requirements.txt`, which includes Badread. Everything below runs from the repository root in the `nanomix` environment.

## How to use

Here, we explain how to run every step of the pipeline, from the species consensus to the simulation of reads, training, inference and evaluation, as well as the usage of the pretrained models.

### 1. Species consensus

A community is defined by one FASTA per species holding the 16S copies of its strains, in `data/reference/mock_community/<community>/`. We start from these copies and build one consensus sequence per species. The copies are aligned with MAFFT and the majority base of each column is kept. The consensus sequences are the BLAST database and the reconstruction target of the decoder. We run:

```bash
python scripts/build_species_consensus.py --community <community>
```

It writes `data/reference/consensus/<community>/species_ref.fasta` and its BLAST database, then prints `K`, `taxonomy_to_idx` and `species_lengths`. We create `config/<community>.yaml` from this output, following `config/zymo_d6306.yaml`.

### 2. Simulated reads

We then simulate the reads with Badread, from the strains of each species, under three noise profiles (low, med, high). The reads are balanced over species and over the 16S copies of each species, and each read is written on the forward strand. We generate a training set and a test set with:

```bash
python scripts/simulate_nanopore_data.py --config config/<community>.yaml --n-train 300000 --n-test 30000
```

`bad.fastq` and `mapping.tsv` (species, strain and identity of each read) are written to `train_dir` and `test_dir`. 

*Remark.* `--n-train` and `--n-test` must be at least 3 x K x the largest number of 16S copies of a species, otherwise Badread receives a null quantity and fails.

### 3. Training

The model is trained on the simulated training reads, with one mixture component per species. We train with:

```bash
bash run_train.sh config/<community>.yaml
```

Checkpoints are written to `checkpoints/<community>/nanomixformer-<community>-k<K>-{best,last}.pt`, and logs and latent projections to `results/<community>/training/`. To resume, set `RESUME=<checkpoint>`. Training uses `device` from the config (`cuda` by default, `cpu` otherwise).

*Remark.* The architecture and the training hyperparameters (`latent_dim`, `d_model`, `nhead`, `num_layers`, `dim_feedforward`, `batch_size`, `lr`, ...) are set in `config/base.yaml` and can be overridden in `config/<community>.yaml`. The same configuration must be used at inference.


### 4. Inference

Finally, we load a trained model, assign the reads to the components, generate one corrected sequence per component and identify it with BLAST:

```python
from nanomixformer import NanoMixFormer

model = NanoMixFormer.from_pretrained("<community>")
read_ids, probs, z = model.predict("path/to/reads")
sequences = model.consensus()
taxa = model.taxonomy()
```

The reads are read from `path/to/reads/bad.fastq`.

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
python scripts/simulate_nanopore_data.py --config config/zymo_d6306.yaml --n-train 0 --n-test 240 --test-dir results/mock1
python scripts/simulate_nanopore_data.py --config config/bei_hm276d.yaml --n-train 0 --n-test 840 --test-dir results/mock2
```

MOCK1 has 30 reads per species (240 reads, 5 min on CPU). MOCK2 has 42 reads per species (840 reads, 13 min on CPU). Its `--n-test` is 3 x 20 x 14, since Clostridium beijerinckii has 14 16S copies.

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

Scores and latent figure of each example dataset, with the definitions of the paper. The reference of each read is its simulated species. Runtime covers model loading, prediction and BLAST on CPU.

```bash
python scripts/evaluate.py --name zymo_d6306 --data results/mock1
python scripts/evaluate.py --name bei_hm276d --data results/mock2
```

| | Precision | Recall | F1 | MAE | RMSE | ARI | NMI | ACC | Runtime (s) |
|---|---|---|---|---|---|---|---|---|---|
| MOCK1 | 0.983 | 0.983 | 0.983 | 0.131 | 0.213 | 0.962 | 0.965 | 0.983 | 14.5 |
| MOCK2 | 0.993 | 0.993 | 0.993 | 0.072 | 0.112 | 0.985 | 0.989 | 0.993 | 38.1 |

MAE and RMSE are in percentage points.

t-SNE of the latent means `z`, colored by the BLAST taxonomy of the cluster of each read:

<p align="center">
  <img src="figures/mock1_latent.png" width="48%" alt="MOCK1 latent space">
  <img src="figures/mock2_latent.png" width="48%" alt="MOCK2 latent space">
</p>
