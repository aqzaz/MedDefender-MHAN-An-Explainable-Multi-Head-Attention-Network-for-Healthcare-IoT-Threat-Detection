"""
train.py
TrajectoryGuard: Federated Learning Training Loop

Implements Algorithms 1 and 2 from the paper:
  - Algorithm 1: Federated training with DP and gradient compression per client
  - Algorithm 2: Secure homomorphic aggregation at the global server

Key components (Sections 3 and 4):
  - SGD optimizer + momentum=0.9, LR=0.005 (Table 3)
  - Adaptive DP noise decay: sigma from 2.0 to 1.0 over 100 rounds (Eq. 9)
  - Top-10% gradient sparsification (Table 2)
  - Gradient-norm-weighted aggregation (Eq. 5)
  - Personalization regularizer (Eq. 20)
  - 60-90% random client participation per round (Table 2)
  - TensorBoard logging
"""

import os
import copy
import random
import time
import math
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, List, Tuple

import config
from model import (
    TrajectoryGuardModel,
    TrajectoryLoss,
    clip_gradients,
    add_dp_noise,
    compute_dp_noise_sigma,
    apply_sparsification,
    compute_gradient_norm_weights
)
from dataset import client_train_test_split, load_processed, sample_clients
from utils import set_seed, compute_metrics, flatten_params, unflatten_params

os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)
os.makedirs(config.TENSORBOARD_DIR, exist_ok=True)


# ============================================================
# Client Local Training  (Algorithm 1 body)
# ============================================================

def client_local_update(
    client_model:  nn.Module,
    global_params: torch.Tensor,
    train_loader,
    round_num:     int,
    device:        torch.device
) -> Tuple[torch.Tensor, float, float]:
    """
    Local training step on one client device.
    Returns: (sparse_gradient_vector, local_loss, gradient_norm)

    Procedure (Section 3 / Algorithm 1):
      1. Load current global model
      2. Train on local data with personalization regularizer (Eq. 20)
      3. Clip gradients to max_norm (global sensitivity Delta, Eq. 10)
      4. Inject DP noise (Eq. 8 with adaptive sigma, Eq. 9)
      5. Apply Top-k sparsification (Section 3.1)
    """
    client_model.train()
    criterion = TrajectoryLoss(lambda_reg=config.PERSONALIZATION_LAMBDA)
    optimizer = optim.SGD(
        client_model.parameters(),
        lr=config.LEARNING_RATE * (config.LR_DECAY_FACTOR ** round_num),
        momentum=config.MOMENTUM
    )

    total_loss = 0.0
    steps = 0

    # Section 4: local_epochs=1 per round
    for epoch in range(config.LOCAL_EPOCHS):
        for batch_feats, batch_labels in train_loader:
            batch_feats   = batch_feats.to(device)
            batch_labels  = batch_labels.to(device)

            optimizer.zero_grad()
            logits = client_model(batch_feats)

            # Personalization loss: CE + lambda * ||theta_i - theta||^2  (Eq. 20)
            local_params_flat  = flatten_params(client_model)
            loss = criterion(logits, batch_labels, local_params_flat, global_params)

            loss.backward()

            # Step 3: gradient clipping (global sensitivity, Eq. 10)
            clip_gradients(client_model, max_norm=config.GRAD_CLIP_NORM)

            # Step 4: add adaptive DP noise (Eq. 8 + Eq. 9)
            sigma_t = compute_dp_noise_sigma(round_num)
            add_dp_noise(client_model, sigma=sigma_t)

            # Step 5: Top-k sparsification (Section 3.1 / Table 2)
            sparse_grad = apply_sparsification(client_model, config.TOP_K_FRACTION)

            optimizer.step()

            total_loss += loss.item()
            steps += 1

    avg_loss = total_loss / max(steps, 1)

    # Gradient norm for quality-based aggregation weight (Eq. 5)
    grad_norm = client_model.get_gradient_vector().norm().item()

    return sparse_grad.cpu(), avg_loss, grad_norm


# ============================================================
# Secure Aggregation  (Algorithm 2)
# ============================================================

def secure_aggregate(
    client_updates: List[Tuple[torch.Tensor, int, float]],
    total_samples: int,
    device: torch.device
) -> torch.Tensor:
    """
    Algorithm 2: Weighted secure aggregation of client gradient updates.
    In production this is done over CKKS homomorphic ciphertexts;
    here we simulate the algebraic result (additive homomorphism property).

    client_updates: list of (sparse_grad_vec, n_i, grad_norm_i)
    total_samples: total n = sum(n_i) across participants

    Combined weight: omega_i = alpha_i * w_i / sum_j(alpha_j * w_j)
    where alpha_i = ||g_i|| / sum_j ||g_j||   (Eq. 5)
          w_i    = n_i / n                      (Eq. 4)
    """
    grad_norms = [gu[2] for gu in client_updates]
    data_sizes = [gu[1] for gu in client_updates]

    # Data-size weights w_i = n_i / n
    w = [ni / total_samples for ni in data_sizes]

    # Gradient-norm quality weights alpha_i
    alpha = compute_gradient_norm_weights(grad_norms)

    # Combined omega_i = alpha_i * w_i  (normalized)
    raw_omega = [a * wi for a, wi in zip(alpha, w)]
    sum_omega = sum(raw_omega) + 1e-10
    omega = [o / sum_omega for o in raw_omega]

    # Aggregate: delta_theta = sum_i omega_i * delta_theta_i
    # (In real deployment, this sum is performed on CKKS ciphertexts)
    agg = torch.zeros_like(client_updates[0][0])
    for (grad, _, _), om in zip(client_updates, omega):
        agg += om * grad.to(device)

    return agg


# ============================================================
# Global Model Update  (Eq. 23)
# ============================================================

def apply_global_update(
    global_model: nn.Module,
    agg_gradient: torch.Tensor,
    lr: float
):
    """
    theta_{t+1} = theta_t - eta * Delta_theta_t  (Eq. 23)
    """
    offset = 0
    for p in global_model.parameters():
        numel = p.numel()
        update_chunk = agg_gradient[offset:offset + numel].view_as(p).to(p.device)
        p.data.sub_(lr * update_chunk)
        offset += numel


# ============================================================
# Evaluation Helper
# ============================================================

@torch.no_grad()
def evaluate_global(global_model: nn.Module, test_loaders: dict, device: torch.device):
    """Aggregate evaluation across all client test sets."""
    global_model.eval()
    all_preds, all_labels = [], []
    for uid, loaders in test_loaders.items():
        for feats, labels in loaders["test"]:
            feats  = feats.to(device)
            logits = global_model(feats)
            preds  = logits.argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return compute_metrics(all_preds, all_labels)


# ============================================================
# Main Training Loop
# ============================================================

def train(dataset_name: str = config.DATASET_NAME):
    set_seed(config.SEED)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load processed data
    client_data, bbox = load_processed(dataset_name)
    client_loaders = client_train_test_split(client_data)
    client_ids = list(client_loaders.keys())
    print(f"Total clients: {len(client_ids)}")

    # Dataset sizes per client (for aggregation weights)
    client_sizes = {uid: len(client_data[uid]["features"]) for uid in client_ids}
    total_samples = sum(client_sizes.values())

    # Initialize global model
    global_model = TrajectoryGuardModel().to(device)
    print(f"Global model parameters: {global_model.count_parameters():,}")

    writer = SummaryWriter(log_dir=config.TENSORBOARD_DIR)
    best_acc = 0.0
    history = {"round": [], "loss": [], "accuracy": [], "f1": [], "sigma": []}

    print(f"\nStarting TrajectoryGuard Federated Training")
    print(f"  Rounds:      {config.NUM_ROUNDS}")
    print(f"  Clients:     {len(client_ids)}")
    print(f"  Participation: {config.PARTICIPATION_RATE[0]*100:.0f}-{config.PARTICIPATION_RATE[1]*100:.0f}%")
    print(f"  DP budget:   epsilon={config.DP_EPSILON_TARGET}, sigma_init={config.DP_NOISE_SIGMA_INIT}")
    print(f"  Top-k:       {config.TOP_K_FRACTION*100:.0f}% sparsification")
    print("=" * 60)

    for round_num in range(config.NUM_ROUNDS):
        round_start = time.time()
        global_params = flatten_params(global_model).to(device)
        sigma_t = compute_dp_noise_sigma(round_num)

        # Sample participating clients (Section 4 / Table 2)
        participants = sample_clients(client_ids, round_num)

        client_updates = []
        round_losses = []

        for uid in participants:
            # Each client starts from a copy of the global model
            local_model = copy.deepcopy(global_model).to(device)
            loader = client_loaders[uid]

            sparse_grad, local_loss, grad_norm = client_local_update(
                local_model,
                global_params.clone(),
                loader["train"],
                round_num,
                device
            )
            n_i = client_sizes[uid]
            client_updates.append((sparse_grad, n_i, grad_norm))
            round_losses.append(local_loss)

        # Secure aggregation (Algorithm 2)
        participant_sizes = [client_sizes[uid] for uid in participants]
        participant_total = sum(participant_sizes)

        agg_grad = secure_aggregate(client_updates, participant_total, device)

        # Update global model (Eq. 23)
        lr_t = config.LEARNING_RATE * (config.LR_DECAY_FACTOR ** round_num)
        apply_global_update(global_model, agg_grad, lr_t)

        round_time = time.time() - round_start
        avg_loss = float(np.mean(round_losses))
        history["round"].append(round_num)
        history["loss"].append(avg_loss)
        history["sigma"].append(sigma_t)

        # Log to TensorBoard
        writer.add_scalar("train/loss", avg_loss, round_num)
        writer.add_scalar("train/dp_sigma", sigma_t, round_num)
        writer.add_scalar("train/num_clients", len(participants), round_num)
        writer.add_scalar("train/lr", lr_t, round_num)
        writer.add_scalar("train/round_time_sec", round_time, round_num)

        # Validation (every LOG_INTERVAL rounds or at final round)
        if round_num % config.LOG_INTERVAL == 0 or round_num == config.NUM_ROUNDS - 1:
            metrics = evaluate_global(global_model, client_loaders, device)
            acc = metrics["accuracy"]
            f1  = metrics["f1"]
            history["accuracy"].append(acc)
            history["f1"].append(f1)
            writer.add_scalar("val/accuracy", acc, round_num)
            writer.add_scalar("val/f1",       f1,  round_num)
            print(
                f"Round {round_num:3d}/{config.NUM_ROUNDS} | "
                f"Loss: {avg_loss:.4f} | Acc: {acc*100:.2f}% | "
                f"F1: {f1:.4f} | Sigma: {sigma_t:.4f} | "
                f"Clients: {len(participants)} | Time: {round_time:.1f}s"
            )

            # Save best model
            if acc > best_acc:
                best_acc = acc
                torch.save({
                    "round": round_num,
                    "model_state": global_model.state_dict(),
                    "accuracy": acc,
                    "f1": f1,
                    "dp_sigma": sigma_t
                }, config.BEST_MODEL_PATH)
                print(f"  [Saved best model: acc={acc*100:.2f}%]")

        # Save last checkpoint every round
        torch.save({
            "round": round_num,
            "model_state": global_model.state_dict(),
            "history": history
        }, config.LAST_MODEL_PATH)

        # Early stopping (Section 3 practical considerations)
        if len(history["loss"]) > 5:
            recent = history["loss"][-5:]
            if max(recent) - min(recent) < config.EARLY_STOP_DELTA:
                print(f"Early stopping at round {round_num}: loss plateau.")
                break

    writer.close()

    # Save training history
    hist_path = os.path.join(config.RESULTS_DIR, "training_history.pkl")
    with open(hist_path, "wb") as f:
        pickle.dump(history, f)
    print(f"\nTraining complete. Best accuracy: {best_acc*100:.2f}%")
    print(f"Checkpoints saved to: {config.CHECKPOINT_DIR}")
    return history


if __name__ == "__main__":
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else config.DATASET_NAME
    train(ds)
