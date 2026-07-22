"""
inference.py
TrajectoryGuard: Single-Sample Inference

Accepts a single GPS trajectory (list of lat/lon/timestamp points),
runs next-destination prediction, and visualizes the result.
"""

import os
import sys
import math
import json
import pickle
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from model import TrajectoryGuardModel
from dataset import extract_features, segment_trips, pad_or_truncate

os.makedirs(config.RESULTS_DIR, exist_ok=True)

DESTINATION_LABELS = [
    "Home",
    "Workplace",
    "Shopping Center",
    "Restaurant / Food",
    "Park / Recreation",
    "Transportation Hub",
    "Education / School",
    "Healthcare",
    "Entertainment",
    "Other Commercial",
    "Other / Unknown"
]


def load_model_for_inference():
    """Load best checkpoint for inference."""
    if not os.path.exists(config.BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"No checkpoint found at {config.BEST_MODEL_PATH}. "
            "Run train.py first."
        )
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model  = TrajectoryGuardModel().to(device)
    ckpt   = torch.load(config.BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device


def load_bbox():
    """Load normalization statistics from preprocessing."""
    processed_path = (config.GEOLIFE_PROCESSED
                      if config.DATASET_NAME == "geolife"
                      else config.TDRIVE_PROCESSED)
    if not os.path.exists(processed_path):
        # Use GeoLife Beijing bounding box defaults
        return (39.9, 0.1, 116.4, 0.1)
    with open(processed_path, "rb") as f:
        data = pickle.load(f)
    return data["bbox"]


def preprocess_trajectory(gps_points, bbox):
    """
    gps_points: list of dicts or tuples (lat, lon, timestamp_unix)
    Returns: torch.Tensor of shape (1, MAX_SEQ_LEN, feat_dim)
    """
    if isinstance(gps_points[0], dict):
        points = [(p["lat"], p["lon"], p["timestamp"]) for p in gps_points]
    else:
        points = [(p[0], p[1], p[2]) for p in gps_points]

    feats  = extract_features(points)
    padded = pad_or_truncate(feats, config.MAX_SEQ_LEN, feats.shape[1])

    # Normalize lat/lon
    lat_mean, lat_std, lon_mean, lon_std = bbox
    padded[:, 0] = (padded[:, 0] - lat_mean) / (lat_std + 1e-8)
    padded[:, 1] = (padded[:, 1] - lon_mean) / (lon_std + 1e-8)

    return torch.tensor(padded, dtype=torch.float32).unsqueeze(0)  # (1, T, D)


@torch.no_grad()
def predict(model, feats_tensor, device):
    """Run forward pass and return probabilities and predicted class."""
    feats_tensor = feats_tensor.to(device)
    logits = model(feats_tensor)
    probs  = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    pred_class = int(np.argmax(probs))
    return pred_class, probs


def visualize_prediction(gps_points, pred_class, probs, save_path):
    """Visualize the input trajectory and prediction result."""
    if isinstance(gps_points[0], dict):
        lats = [p["lat"] for p in gps_points]
        lons = [p["lon"] for p in gps_points]
    else:
        lats = [p[0] for p in gps_points]
        lons = [p[1] for p in gps_points]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Trajectory plot
    ax1.plot(lons, lats, "b-o", markersize=3, linewidth=1.5, alpha=0.7, label="Trajectory")
    ax1.plot(lons[0],  lats[0],  "gs", markersize=10, zorder=5, label="Start")
    ax1.plot(lons[-1], lats[-1], "r*", markersize=14, zorder=5,
             label=f"End (Predicted: {DESTINATION_LABELS[pred_class]})")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("Input GPS Trajectory", fontsize=13)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Probability bar chart
    top_k = 5
    top_idx  = np.argsort(probs)[::-1][:top_k]
    top_probs = probs[top_idx]
    top_names = [DESTINATION_LABELS[i] for i in top_idx]
    colors = ["#2196F3" if i != pred_class else "#F44336" for i in top_idx]

    bars = ax2.barh(range(top_k), top_probs * 100, color=colors)
    ax2.set_yticks(range(top_k))
    ax2.set_yticklabels(top_names, fontsize=10)
    ax2.set_xlabel("Prediction Probability (%)")
    ax2.set_title(f"Next Destination Prediction\n(Predicted: {DESTINATION_LABELS[pred_class]})",
                  fontsize=13)
    ax2.set_xlim(0, 100)
    for bar, prob in zip(bars, top_probs):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f"{prob*100:.1f}%", va="center", fontsize=9)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.invert_yaxis()

    plt.suptitle("TrajectoryGuard - Privacy-Preserving Mobility Prediction",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Visualization saved to: {save_path}")


def run_inference(input_path=None):
    """
    Main inference entry point.
    input_path: JSON file with list of GPS points, each {lat, lon, timestamp}.
    If None, generates a synthetic demo trajectory.
    """
    model, device = load_model_for_inference()
    bbox = load_bbox()

    if input_path and os.path.exists(input_path):
        with open(input_path, "r") as f:
            gps_points = json.load(f)
        print(f"Loaded {len(gps_points)} GPS points from {input_path}")
    else:
        # Synthetic demo: simulate commute trajectory in Beijing
        import time as time_mod
        base_ts = 1644800000   # Feb 14 2022 ~08:00 UTC
        gps_points = []
        lat, lon = 39.92, 116.38
        for i in range(60):
            lat += np.random.normal(0.002, 0.001)
            lon += np.random.normal(0.003, 0.001)
            gps_points.append({
                "lat": lat,
                "lon": lon,
                "timestamp": base_ts + i * 60
            })
        print(f"Using synthetic demo trajectory ({len(gps_points)} points).")

    # Preprocess
    feats_tensor = preprocess_trajectory(gps_points, bbox)

    # Predict
    pred_class, probs = predict(model, feats_tensor, device)

    print(f"\nPredicted destination: {DESTINATION_LABELS[pred_class]}")
    print(f"Confidence: {probs[pred_class]*100:.1f}%")
    print("\nTop-5 predictions:")
    for idx in np.argsort(probs)[::-1][:5]:
        print(f"  {DESTINATION_LABELS[idx]:<25} {probs[idx]*100:.1f}%")

    # Visualize and save
    out_path = os.path.join(config.RESULTS_DIR, "inference_result.png")
    visualize_prediction(gps_points, pred_class, probs, out_path)

    return pred_class, probs


if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else None
    run_inference(input_file)
