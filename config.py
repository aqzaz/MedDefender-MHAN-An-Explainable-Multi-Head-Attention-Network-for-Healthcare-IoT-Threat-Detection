"""
config.py
TrajectoryGuard: Personalized and Differentially Private Federated Learning
for Mobility Data Mining

All settings derived directly from the paper (Tables 2, 3, and Sections 3 and 4).
"""

import os

# ============================================================
# Paths
# ============================================================
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR   = os.path.join(BASE_DIR, "results")
FIGURES_DIR   = os.path.join(BASE_DIR, "figures")

GEOLIFE_RAW_DIR = os.path.join(DATA_DIR, "geolife_raw")
TDRIVE_RAW_DIR  = os.path.join(DATA_DIR, "tdrive_raw")
GEOLIFE_PROCESSED = os.path.join(DATA_DIR, "geolife_processed.pkl")
TDRIVE_PROCESSED  = os.path.join(DATA_DIR, "tdrive_processed.pkl")

BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "trajectoryguard_best.pt")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "trajectoryguard_last.pt")

# ============================================================
# Dataset Settings  (Section 4 / Table 1)
# ============================================================
DATASET_NAME   = "geolife"     # "geolife" or "tdrive"

GEOLIFE_URL    = "https://www.microsoft.com/en-us/download/details.aspx?id=52367"
TDRIVE_URL     = "https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/"

# Preprocessing
STOP_DURATION_THRESHOLD_MIN = 5    # segment trips at pauses > 5 minutes (Section 4)
MAX_SEQ_LEN  = 128                 # pad/truncate to 128 points per trajectory (Section 3.3)
EMBED_DIM    = 64                  # input embedding dimension per GPS point (Section 3.3)
NUM_CLASSES  = 11                  # 10 destination classes + 1 "other" (Section 4 task def)

# Train/test split  (Section 4 - 80/20 time-based per user)
TRAIN_RATIO = 0.80
TEST_RATIO  = 0.20

# ============================================================
# Model Architecture  (Section 3.3)
# ============================================================
INPUT_DIM     = 64       # embedding dimension per GPS point
LSTM_HIDDEN   = 128      # hidden dim per direction in BiLSTM
LSTM_LAYERS   = 2        # two-layer BiLSTM
ATTN_DIM      = 256      # output of temporal self-attention pooling (128*2 directions)
FC_HIDDEN     = 128      # two FC layers of width 128
DROPOUT       = 0.3
OUTPUT_DIM    = NUM_CLASSES   # softmax classification head

# Feature columns (lat, lon, timestamp, speed, acceleration, bearing = 6 raw features)
NUM_RAW_FEATURES = 6
# Cyclic time embeddings: hour_sin, hour_cos, weekday_sin, weekday_cos = 4 dims
NUM_TIME_EMBED   = 4
# Total input feature per point before projection
INPUT_FEATURE_DIM = NUM_RAW_FEATURES + NUM_TIME_EMBED  # 10

# ============================================================
# Federated Learning Settings  (Section 4 / Table 3)
# ============================================================
NUM_CLIENTS          = 100       # simulated edge devices (Section 4)
PARTICIPATION_RATE   = (0.6, 0.9)   # 60-90% random subset per round (Section 4 / Table 2)
NUM_ROUNDS           = 100       # communication rounds (Section 4)
TOP_K_FRACTION       = 0.10      # Top-10% gradient sparsification (Section 3.1 / Table 2)

# Non-IID simulation  (Section 4 task definitions)
DIRICHLET_ALPHA      = 0.5       # standard setting; use 0.1 for extreme non-IID

# ============================================================
# Optimization  (Section 4 / Table 3)
# ============================================================
OPTIMIZER        = "sgd"
LEARNING_RATE    = 0.005        # initial LR (Table 3)
MOMENTUM         = 0.9          # SGD momentum (Table 3)
BATCH_SIZE       = 32           # mini-batch size per client (Table 3)
LOCAL_EPOCHS     = 1            # local epochs per round (standard FL setting)
LR_DECAY_FACTOR  = 0.99        # multiplicative LR decay per round

# ============================================================
# Differential Privacy  (Section 3.1 / Tables 2 and 5)
# ============================================================
DP_NOISE_SIGMA_INIT  = 2.0     # initial noise variance (Section 4 setup)
DP_NOISE_SIGMA_FINAL = 1.0     # final noise variance after 100 rounds (Table 2)
DP_EPSILON_TARGET    = 0.9     # target privacy budget (Table 2)
DP_DELTA             = 1e-5    # delta for (epsilon, delta)-DP
DP_NOISE_DECAY_RATE  = 0.05    # lambda in sigma_t^2 = sigma_0^2 / (1 + lambda*t) (Eq. 9)
GRAD_CLIP_NORM       = 1.0     # gradient clipping bound (global sensitivity Delta)

# ============================================================
# Secure Aggregation / Encryption  (Section 3.2)
# ============================================================
USE_HOMOMORPHIC_ENCRYPTION = True
CKKS_POLY_MODULUS_DEGREE   = 8192    # ring dimension (Section 3.2)
CKKS_SECURITY_LEVEL        = 128     # bits (Section 3.2)

# ============================================================
# Personalization  (Eq. 20 / Table 3)
# ============================================================
PERSONALIZATION_LAMBDA = 0.01   # regularization coefficient lambda in Eq. 20

# ============================================================
# Training and Logging
# ============================================================
SEED             = 42
LOG_INTERVAL     = 10          # log every N rounds
EARLY_STOP_DELTA = 1e-4        # threshold for early stopping
TENSORBOARD_DIR  = os.path.join(RESULTS_DIR, "tb_logs")
DEVICE           = "cuda"       # "cuda" or "cpu"

# NVIDIA A100 cluster (Section 4 setup)
USE_DDP = False  # set True when running on multi-GPU cluster
