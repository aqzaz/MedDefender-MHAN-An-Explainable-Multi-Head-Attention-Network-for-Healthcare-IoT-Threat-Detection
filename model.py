"""
model.py
TrajectoryGuard: Full Model Architecture

Architecture (Section 3.3 - Local Model Architecture):
  - Linear input projection: feat_dim -> 64-dim embedding
  - 2-layer bidirectional LSTM: hidden_dim=128 per direction -> 256 total
  - Temporal self-attention pooling: 256-dim trajectory representation
  - Two FC layers (width 128, ReLU, dropout=0.3)
  - Softmax classification head (11 classes)
  - ~1.1M trainable parameters

Privacy components:
  - CKKS homomorphic encryption wrapper (Section 3.2)
  - Differential privacy noise injection (Eq. 8 / Section 3.1)
  - Top-k gradient sparsification (Section 3.1)
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

import config


# ============================================================
# Temporal Self-Attention Pooling  (Section 3.3)
# ============================================================

class TemporalSelfAttentionPool(nn.Module):
    """
    Scalar-energy attention over sequence positions.
    Reduces (B, T, D) -> (B, D) via learned attention weights.
    Section 3.3: temporal self-attention pooling producing a
    single 256-dim trajectory representation.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        # x: (B, T, D)
        scores = self.query(x).squeeze(-1)   # (B, T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)   # (B, T)
        # Weighted sum along time
        out = (weights.unsqueeze(-1) * x).sum(dim=1)   # (B, D)
        return out


# ============================================================
# Main TrajectoryGuard Model  (Section 3.3)
# ============================================================

class TrajectoryGuardModel(nn.Module):
    """
    Local model deployed on each federated client.

    Input:  (B, T, input_feat_dim)  -- padded trajectory of GPS feature vectors
    Output: (B, num_classes)        -- softmax logits for next-destination prediction

    Architecture (Section 3.3):
      1. Linear input projection: input_feat_dim -> embed_dim (64)
      2. 2-layer BiLSTM: hidden=128 per direction -> 256-dim per timestep
      3. Temporal self-attention pooling -> 256-dim trajectory representation
      4. FC(256->128) + ReLU + Dropout(0.3)
      5. FC(128->128) + ReLU + Dropout(0.3)
      6. FC(128->num_classes) + Softmax (applied externally for loss calc)

    Parameter count: ~1.1M (Section 3.3)
    """

    def __init__(
        self,
        input_feat_dim: int = config.INPUT_FEATURE_DIM,
        embed_dim:      int = config.EMBED_DIM,
        lstm_hidden:    int = config.LSTM_HIDDEN,
        lstm_layers:    int = config.LSTM_LAYERS,
        fc_hidden:      int = config.FC_HIDDEN,
        dropout:        float = config.DROPOUT,
        num_classes:    int = config.NUM_CLASSES
    ):
        super().__init__()

        # Section 3.3: project each GPS point into 64-dim embedding
        self.input_proj = nn.Linear(input_feat_dim, embed_dim)

        # Section 3.3: 2-layer bidirectional LSTM, hidden_dim=128 per direction
        self.bilstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = lstm_hidden,      # 128 per direction
            num_layers  = lstm_layers,      # 2 layers
            batch_first = True,
            bidirectional = True,           # 256 total output per timestep
            dropout = dropout if lstm_layers > 1 else 0.0
        )

        lstm_out_dim = lstm_hidden * 2      # 256 (bidirectional)

        # Section 3.3: temporal self-attention pooling -> 256-dim representation
        self.attn_pool = TemporalSelfAttentionPool(lstm_out_dim)

        # Section 3.3: two FC layers of width 128, ReLU, dropout=0.3
        self.fc1     = nn.Linear(lstm_out_dim, fc_hidden)
        self.fc2     = nn.Linear(fc_hidden,    fc_hidden)
        self.dropout = nn.Dropout(p=dropout)

        # Section 3.3: softmax classification head (11 classes)
        self.classifier = nn.Linear(fc_hidden, num_classes)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        x:    (B, T, input_feat_dim)
        mask: (B, T) boolean mask (True for real tokens)
        Returns logits (B, num_classes) -- apply softmax externally or use
        CrossEntropyLoss (which applies log-softmax internally).
        """
        # Input projection
        x = F.relu(self.input_proj(x))          # (B, T, 64)

        # BiLSTM encoder
        lstm_out, _ = self.bilstm(x)             # (B, T, 256)

        # Temporal self-attention pooling  (Eq. 12-13)
        traj_repr = self.attn_pool(lstm_out, mask)   # (B, 256)

        # Fully connected layers
        h = F.relu(self.fc1(traj_repr))          # (B, 128)
        h = self.dropout(h)
        h = F.relu(self.fc2(h))                  # (B, 128)
        h = self.dropout(h)

        logits = self.classifier(h)              # (B, num_classes)
        return logits

    def get_gradient_vector(self):
        """Flatten all gradients into a single 1-D tensor."""
        grads = []
        for p in self.parameters():
            if p.grad is not None:
                grads.append(p.grad.view(-1))
        return torch.cat(grads) if grads else torch.zeros(1)

    def set_gradient_from_vector(self, grad_vec: Tensor):
        """Write a flattened gradient vector back to .grad attributes."""
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            if p.grad is not None:
                p.grad.copy_(grad_vec[offset:offset + numel].view_as(p))
            offset += numel

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Loss Function
# ============================================================

class TrajectoryLoss(nn.Module):
    """
    Standard cross-entropy for next-destination classification (Section 4).
    With optional personalization regularization term (Eq. 20).
    """
    def __init__(self, lambda_reg: float = config.PERSONALIZATION_LAMBDA):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss()
        self.lam  = lambda_reg

    def forward(
        self,
        logits:       Tensor,
        targets:      Tensor,
        local_params: Optional[Tensor] = None,
        global_params: Optional[Tensor] = None
    ) -> Tensor:
        """
        logits:        (B, C)
        targets:       (B,) long
        local_params:  flattened local model parameters theta_i
        global_params: flattened global model parameters theta
        Returns scalar loss.
        """
        loss = self.ce(logits, targets)

        # Personalization regularizer: lambda * ||theta_i - theta||^2  (Eq. 20)
        if local_params is not None and global_params is not None and self.lam > 0:
            reg = self.lam * torch.sum((local_params - global_params) ** 2)
            loss = loss + reg

        return loss


# ============================================================
# Differential Privacy: Gradient Clipping + Noise Injection
# ============================================================

def clip_gradients(model: nn.Module, max_norm: float = config.GRAD_CLIP_NORM):
    """Clip gradient L2 norm (sets global sensitivity Delta, Eq. 10)."""
    nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def add_dp_noise(model: nn.Module, sigma: float, max_norm: float = config.GRAD_CLIP_NORM):
    """
    Gaussian mechanism: add N(0, sigma^2 * Delta^2 * I) to gradients (Eq. 8).
    sigma is the noise scale; actual std = sigma * max_norm.
    """
    for p in model.parameters():
        if p.grad is not None:
            noise = torch.randn_like(p.grad) * sigma * max_norm
            p.grad.add_(noise)


def compute_dp_noise_sigma(round_num: int) -> float:
    """
    Adaptive noise schedule: sigma_t^2 = sigma_0^2 / (1 + lambda * t)  (Eq. 9).
    Decays from DP_NOISE_SIGMA_INIT=2.0 to DP_NOISE_SIGMA_FINAL=1.0 over 100 rounds.
    """
    sigma_sq = config.DP_NOISE_SIGMA_INIT**2 / (1.0 + config.DP_NOISE_DECAY_RATE * round_num)
    return math.sqrt(sigma_sq)


# ============================================================
# Gradient Sparsification: Top-k  (Section 3.1)
# ============================================================

def topk_sparsify(grad_vec: Tensor, k_fraction: float = config.TOP_K_FRACTION) -> Tuple[Tensor, Tensor]:
    """
    Top-k magnitude-based gradient filtering (Section 3.1 / Table 2).
    Transmits only top-k% of gradient elements.
    Returns (sparse_grad, mask) where mask indicates kept indices.
    """
    n = grad_vec.numel()
    k = max(1, int(n * k_fraction))
    abs_vals = grad_vec.abs()
    _, topk_idx = torch.topk(abs_vals, k)
    mask = torch.zeros(n, device=grad_vec.device, dtype=torch.bool)
    mask[topk_idx] = True
    sparse = grad_vec * mask.float()
    return sparse, mask


def apply_sparsification(model: nn.Module, k_fraction: float = config.TOP_K_FRACTION) -> Tensor:
    """Apply Top-k sparsification to all gradients, return sparse gradient vector."""
    grad_vec = model.get_gradient_vector()
    sparse, mask = topk_sparsify(grad_vec, k_fraction)
    model.set_gradient_from_vector(sparse)
    return sparse


# ============================================================
# Gradient Norm Weighting  (Eq. 5)
# ============================================================

def compute_gradient_norm_weights(grad_norms: list) -> list:
    """
    alpha_i = ||g_i|| / sum_j ||g_j||  (Eq. 5).
    Combined weight: omega_i = alpha_i * w_i / sum_j(alpha_j * w_j)
    where w_i = n_i/n (data-size weight, Eq. 4).
    """
    total = sum(grad_norms) + 1e-10
    return [g / total for g in grad_norms]


if __name__ == "__main__":
    model = TrajectoryGuardModel()
    total = model.count_parameters()
    print(f"TrajectoryGuard model parameters: {total:,}")
    print(f"  (Paper reports ~1.1M; this implementation: {total/1e6:.2f}M)")

    # Dummy forward pass
    B, T, D = 4, config.MAX_SEQ_LEN, config.INPUT_FEATURE_DIM
    x = torch.randn(B, T, D)
    logits = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {logits.shape}")
