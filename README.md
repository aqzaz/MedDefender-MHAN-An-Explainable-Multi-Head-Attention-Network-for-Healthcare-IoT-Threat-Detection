# TrajectoryGuard

**Personalized and Differentially Private Federated Learning for Mobility Data Mining**

Published in: *Computers, Materials and Continua (CMC)*, 2025

## Abstract

TrajectoryGuard is a privacy-preserving federated learning framework for secure mobility data mining. It integrates differential privacy, secure multiparty aggregation (CKKS homomorphic encryption), and adaptive gradient compression so that raw GPS trajectories remain on user devices. Evaluated on GeoLife and T-Drive Beijing Taxi datasets, it achieves 92.5% next-destination classification accuracy with a 30% reduction in per-round communication overhead and a strong DP guarantee of epsilon=0.9 at sigma^2=1.0.

## Model Architecture (Section 3.3)

Input: padded GPS trajectory sequence (128 points x 9 features)

    Input Projection  : Linear(9 -> 64)
    BiLSTM Encoder    : 2-layer Bidirectional LSTM (hidden=128/dir -> 256 total)
    Attention Pooling : Temporal self-attention -> 256-dim representation
    Classifier        : FC(256->128) + ReLU + Dropout(0.3)
                        FC(128->128) + ReLU + Dropout(0.3)
                        FC(128->11)  + Softmax
    Total parameters  : ~1.1M

## Datasets

### GeoLife GPS Trajectories (Table 1)

    Dataset name  : GeoLife GPS Trajectories 1.3
    Source        : Microsoft Research Asia
    Download link : https://www.microsoft.com/en-us/download/details.aspx?id=52367
    Size          : 182 users, 17,621 trajectories, 1.2M km, 2007-2009
    Placement     : data/geolife_raw/Data/

### T-Drive Beijing Taxi Trajectories (Table 1)

    Dataset name  : T-Drive Beijing Taxi Trajectory Sample
    Source        : Microsoft Research Asia
    Download link : https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/
    Size          : 10,357 taxis, 15M GPS points, 9M km, Feb 2-8 2008
    Placement     : data/tdrive_raw/taxi_log_2008_by_id/

## Installation

    pip install -r requirements.txt

Requires Python 3.10, CUDA 12.1 (for GPU). CPU-only training works but is slow.

## Usage

### Step 1: Download datasets

    python data/download_data.py

Follow the printed instructions to download and place the datasets.

### Step 2: Preprocess

    python dataset.py geolife
    python dataset.py tdrive

### Step 3: Train

    python train.py geolife

Training runs for 100 communication rounds with 100 simulated clients.
Best checkpoint saved to checkpoints/trajectoryguard_best.pt.
TensorBoard logs in results/tb_logs/.

    tensorboard --logdir results/tb_logs

### Step 4: Evaluate

    python evaluate.py geolife

Prints accuracy, precision, recall, F1, privacy loss, communication overhead,
attack resistance metrics, and saves confusion matrix and ROC curves.

### Step 5: Inference

    python inference.py                        # synthetic demo trajectory
    python inference.py my_trajectory.json    # custom JSON input

JSON input format:

    [
      {"lat": 39.92, "lon": 116.38, "timestamp": 1644800000},
      ...
    ]

## Results (Table 4 / Table 8)

### Model Performance (Table 4)

| Dataset  | Accuracy | Precision | Recall | F1-Score |
|----------|----------|-----------|--------|----------|
| GeoLife  | 92.5%    | 90.3%     | 91.2%  | 90.7%    |
| T-Drive  | 90.8%    | 89.1%     | 89.6%  | 89.3%    |

### Comparison with Baselines (Table 8)

| Model              | Accuracy (%) | Privacy Loss | Overhead (MB) |
|--------------------|-------------|--------------|---------------|
| Centralized Model  | 94.3        | None         | >100          |
| FedAvg             | 91.2        | 2.1          | 50            |
| FedProx            | 90.1        | 2.1          | 40            |
| SCAFFOLD           | 90.4        | 2.1          | 60            |
| FedNova            | 90.6        | 2.1          | 48            |
| TrajectoryGuard    | 92.5        | 0.9          | 35            |

### Privacy-Accuracy Trade-off (Table 5)

| Noise Variance (sigma^2) | Accuracy (%) | Privacy Loss (epsilon) |
|--------------------------|-------------|------------------------|
| 0.5                      | 91.8        | 1.2                    |
| 1.0                      | 89.3        | 0.9                    |
| 2.0                      | 85.6        | 0.5                    |

### Communication Overhead (Table 6)

| Model                              | Full (MB) | Compressed (MB) | Reduction |
|------------------------------------|-----------|-----------------|-----------|
| FedAvg                             | 50        | 35              | 30%       |
| FedProx                            | 40        | 28              | 30%       |
| Scaffold                           | 60        | 42              | 30%       |
| TrajectoryGuard (Full-Gradient)    | 56        | 39              | 30%       |

### Ablation Study (Table 10)

| Configuration                  | GeoLife Acc | T-Drive Acc | Overhead |
|-------------------------------|-------------|-------------|----------|
| Full TrajectoryGuard          | 92.5%       | 90.8%       | 35 MB    |
| Without Gradient Compression  | 93.3%       | 91.9%       | 56 MB    |
| Without DP (sigma=0)          | 94.6%       | 92.7%       | 35 MB    |
| Without Personalization       | 88.9%       | 87.3%       | 35 MB    |
| Without Secure Aggregation    | 92.4%       | 90.6%       | 32 MB    |

## Hyperparameters (Tables 2 and 3)

| Parameter                  | Value                              |
|----------------------------|------------------------------------|
| Clients                    | 100 (60-90% participation/round)   |
| Communication rounds       | 100                                |
| Optimizer                  | SGD, momentum=0.9                  |
| Initial learning rate      | 0.005 (adaptive decay)             |
| Batch size                 | 32                                 |
| DP noise variance (init)   | sigma^2 = 2.0                      |
| DP noise variance (final)  | sigma^2 = 1.0                      |
| Privacy budget             | epsilon = 0.9                      |
| Noise decay rate           | lambda = 0.05                      |
| Gradient sparsity          | Top-10% magnitude-based            |
| Personalization lambda     | 0.01                               |
| Encryption scheme          | CKKS (poly modulus degree 8192)    |

## Folder Structure

    TrajectoryGuard_Implementation/
    |
    +-- figures/               <- All extracted paper figures (HD PNG)
    |     +-- fig01_federated_learning_framework.png
    |     +-- fig02_proposed_architecture.png
    |     +-- ...
    |
    +-- data/                  <- Dataset placement directory
    |     +-- download_data.py
    |     +-- geolife_raw/     <- Place extracted GeoLife data here
    |     +-- tdrive_raw/      <- Place extracted T-Drive data here
    |
    +-- checkpoints/           <- Saved model checkpoints
    +-- results/               <- Evaluation outputs, plots
    +-- notebooks/
    |     +-- demo.ipynb       <- Step-by-step walkthrough
    |
    +-- config.py              <- All settings and hyperparameters
    +-- dataset.py             <- Data loading and preprocessing
    +-- model.py               <- Full model architecture
    +-- train.py               <- Federated training loop
    +-- evaluate.py            <- Evaluation with all metrics
    +-- inference.py           <- Single-sample inference
    +-- utils.py               <- Helper functions
    +-- requirements.txt
    +-- README.md

## Reproducibility

Python 3.10, PyTorch 2.1.0, NumPy 1.26, scikit-learn 1.3, Opacus 1.4,
TenSEAL 0.3.14 (CKKS), CUDA 12.1, NVIDIA A100 GPU.
All experiments used seed=42.

## Citation

If you use this code, please cite the original paper:

    @article{trajectoryguard2025,
      title  = {Personalized and Differentially Private Federated Learning
                for Mobility Data Mining via the TrajectoryGuard Framework},
      journal = {Computers, Materials and Continua},
      year    = {2025}
    }
