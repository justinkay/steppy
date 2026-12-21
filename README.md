# Steppy: Multi-scale, multi-species wildlife movement forecasting

[Justin Kay](https://justinkay.github.io/), [Scott W. Forrest](https://swforrest.github.io/), and [Sara Beery](https://beerys.github.io/)

**ICLR 2027** [[Paper](https://arxiv.org/abs/2612.24379)]  


We propose a new movement forecasting model, **Steppy**, that produces movement forecasts for any species and any time horizon dynamically at prediction time, leveraging ecologically-inspired architectural designs that enable it to learn useful and shared patterns across species and spatiotemporal scales. 
Steppy outperforms existing state-of-the-art forecasting methods significantly, improving probabilistic forecasting on [MoveBench](https://data.csail.mit.edu/movebench/) by 18% on future trajectories from individuals who appear in the training data and 20% on trajectories for held-out individuals, even without incorporating any explicit environmental predictors. 

### Model architecture

<img width="21509" height="10000" alt="steppy-v5 (1)" src="https://github.com/user-attachments/assets/e234e168-e2b6-4524-b7a2-63fcd2a3c32e" />

Steppy generates probabilistic forecasts of where an animal is likely to be τ units of time in the future. 
**Inputs (bottom):** Steppy's predictions are conditioned on the forecast horizon τ, the animal's taxonomic information, a population-level spatial scale, and the animal's N recent movements, represented as a sequence of discrete spatiotemporal observations recorded by GPS. 
**Encoder (middle):** Each input is tokenized and input to a transformer encoder. Observations receive a relative spatiotemporal encoding based on their distance from each other in world coordinates and time, allowing them to attend to other steps based on their spatial and temporal distance from each other. 
The encoder uses a causal self-attention mask that ensures observations only attend to observations that occur before them.
**Decoder (top):** The hidden representation of each observation token is combined with random Fourier basis features of candidate locations to produce a spatial  prediction of where the animal will be τ units of time in the future.

### Main results
<img width="1716" height="626" alt="Steppy forecasting results by taxon and movement distance" src="https://github.com/user-attachments/assets/06e95158-0475-4a12-8f01-797b1b8c2eef" />

**Steppy outperforms existing state-of-the-art wildlife movement forecasting methods significantly, displaying strong generalization to future time points and new individuals simultaneously.**
Results comprise 110 species aggregated by taxonomy and median per-study maximum movement distance. Lower normalized energy scores are better. The top row is the [MoveBench](https://data.csail.mit.edu/movebench/) _temporal split_ containing held-out future time points of individuals in the training set. The bottom row is the MoveBench _individual split_, containing held-out individuals that were not seen during training.
Steppy is more accurate for every taxonomic grouping and every forecast horizon in MoveBench, and is the only method to consistently outperform the correlated random walk (CRW) baseline in every scenario. On average, Steppy produces 18% better forecasts than the next-best method for held-out future time points of individuals that occur in the training data, and 20% better forecasts for held-out individuals that do not.


## Running Steppy

```bash
pip install -e .
```

### Compile data

We first compile multi-step training inputs into an efficient format for training Steppy.

To compile MoveBench trajectories:

```bash
python -m scripts.prepare_dataset \
  --studies {path/to/movebench}/releases/1.0.0/studies \
  --output artifacts/movebench-1.0.0
```

To compile the expanded dataset (coming soon):

```bash
python -m scripts.prepare_dataset \
  --csv-dir {path/to/csvs/} \
  --studies {path/to/movebench}/releases/1.0.0/studies \
  --output artifacts/production
```

### Run training

```bash
python train.py \
  --config configs/models/steppy.yaml \
  --run-dir runs/production/steppy-seed1
```

To train on Slurm:

```bash
python launch_slurm_train.py \
  --config configs/models/steppy.yaml \
  --run-dir runs/production/steppy-seed1
```

### Run full evaluation on MoveBench

```bash
python full_evaluate.py run \
  --run-dir runs/production/steppy-seed1
```

```bash
python launch_slurm_full_evaluate.py \
  --run-dir runs/production/steppy-seed1
```
