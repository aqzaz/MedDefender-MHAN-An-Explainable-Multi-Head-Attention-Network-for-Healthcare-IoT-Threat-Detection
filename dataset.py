"""
dataset.py
TrajectoryGuard: Dataset Download, Preprocessing, and DataLoader

Datasets (Section 4 / Table 1):
  - GeoLife GPS Trajectories (Microsoft Research Asia, 182 users, 2007-2009)
      Download: https://www.microsoft.com/en-us/download/details.aspx?id=52367
  - T-Drive Beijing Taxi Trajectory (Microsoft Research Asia, 10,357 taxis, Feb 2008)
      Download: https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/

Preprocessing follows Section 4:
  - Trip segmentation on stop durations > 5 minutes
  - GPS coordinate normalization (zero-mean, unit-variance per city bounding box)
  - Feature extraction: speed, acceleration, bearing
  - Cyclic temporal embeddings: hour-of-day, day-of-week
  - Sequence padding/truncation to 128 points (Section 3.3)
  - 80/20 time-based train/test split per user (Section 4)
"""

import os
import math
import pickle
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import Dataset, DataLoader

import config

# ============================================================
# Download helpers
# ============================================================

def download_geolife_instructions():
    """Print manual download instructions for GeoLife dataset."""
    print("=" * 60)
    print("GeoLife Dataset Download Instructions")
    print("=" * 60)
    print("1. Go to:", config.GEOLIFE_URL)
    print("2. Download 'GeoLifeTrajectories1.3.zip'")
    print("3. Extract into:", config.GEOLIFE_RAW_DIR)
    print("   Expected structure:")
    print("   data/geolife_raw/")
    print("     Data/")
    print("       000/")
    print("         Trajectory/")
    print("           20081023025304.plt")
    print("           ...")
    print("       001/")
    print("       ...")
    print("=" * 60)


def download_tdrive_instructions():
    """Print manual download instructions for T-Drive dataset."""
    print("=" * 60)
    print("T-Drive Dataset Download Instructions")
    print("=" * 60)
    print("1. Go to:", config.TDRIVE_URL)
    print("2. Download the taxi trajectory sample ZIP")
    print("3. Extract into:", config.TDRIVE_RAW_DIR)
    print("   Expected structure:")
    print("   data/tdrive_raw/")
    print("     taxi_log_2008_by_id/")
    print("       1.txt")
    print("       2.txt")
    print("       ...")
    print("=" * 60)


# ============================================================
# Feature Engineering Utilities
# ============================================================

def compute_speed(lat1, lon1, lat2, lon2, dt_seconds):
    """Haversine speed in m/s between two GPS points."""
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    dist = 2 * R * math.asin(math.sqrt(a))
    return dist / max(dt_seconds, 1.0)


def compute_bearing(lat1, lon1, lat2, lon2):
    """Bearing in degrees (0-360) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(dlam)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360) % 360


def cyclic_encode(value, period):
    """Encode a cyclic value as (sin, cos) pair."""
    angle = 2 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def extract_features(points):
    """
    points: list of (lat, lon, timestamp_unix)
    Returns: np.array of shape (N, 10)
      cols: lat_norm, lon_norm, lat_raw, lon_raw, speed, accel, bearing,
            hour_sin, hour_cos, weekday_sin, weekday_cos
    Wait -- paper says 6 raw + 4 cyclic = 10 dims before 64-dim projection.
    Actual feature vector per point (Section 3.3):
      lat, lon, speed, acceleration, bearing = 5 kinematic
      hour_sin, hour_cos, weekday_sin, weekday_cos = 4 temporal
    We store lat/lon raw here; caller normalizes per city bounding box.
    """
    N = len(points)
    feats = np.zeros((N, 9), dtype=np.float32)
    for i, (lat, lon, ts) in enumerate(points):
        feats[i, 0] = lat
        feats[i, 1] = lon
        dt = datetime.utcfromtimestamp(ts)
        hs, hc = cyclic_encode(dt.hour + dt.minute/60.0, 24.0)
        ws, wc = cyclic_encode(dt.weekday(), 7.0)
        feats[i, 5] = hs; feats[i, 6] = hc
        feats[i, 7] = ws; feats[i, 8] = wc

    # Speed and acceleration (require pairs of consecutive points)
    speeds = np.zeros(N, dtype=np.float32)
    bearings = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        dt_s = points[i][2] - points[i-1][2]
        speeds[i] = compute_speed(points[i-1][0], points[i-1][1],
                                  points[i][0],   points[i][1], dt_s)
        bearings[i] = compute_bearing(points[i-1][0], points[i-1][1],
                                      points[i][0],   points[i][1])
    speeds[0] = speeds[1] if N > 1 else 0.0
    bearings[0] = bearings[1] if N > 1 else 0.0

    accels = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        dt_s = max(points[i][2] - points[i-1][2], 1.0)
        accels[i] = (speeds[i] - speeds[i-1]) / dt_s
    accels[0] = accels[1] if N > 1 else 0.0

    feats[:, 2] = speeds
    feats[:, 3] = accels
    feats[:, 4] = bearings / 360.0   # normalize bearing to [0,1]
    return feats


def segment_trips(points, stop_minutes=5):
    """
    Segment trajectory into trips at pauses > stop_minutes (Section 4).
    points: sorted list of (lat, lon, timestamp_unix)
    Returns: list of trip-point-lists
    """
    if len(points) < 2:
        return [points] if points else []
    trips = []
    current = [points[0]]
    threshold = stop_minutes * 60.0
    for i in range(1, len(points)):
        gap = points[i][2] - points[i-1][2]
        if gap > threshold:
            if len(current) >= 5:
                trips.append(current)
            current = [points[i]]
        else:
            current.append(points[i])
    if len(current) >= 5:
        trips.append(current)
    return trips


def normalize_coords(trips_feats, bbox):
    """Normalize lat/lon using city bounding box statistics (Section 3.3)."""
    lat_mean, lat_std, lon_mean, lon_std = bbox
    for f in trips_feats:
        f[:, 0] = (f[:, 0] - lat_mean) / (lat_std + 1e-8)
        f[:, 1] = (f[:, 1] - lon_mean) / (lon_std + 1e-8)
    return trips_feats


def assign_destination_labels(trips, n_clusters=10):
    """
    Assign destination labels by clustering trip end-points (Section 4).
    Returns: labels list (0..10, where 10 = 'other'), cluster_centers
    """
    endpoints = np.array([[t[-1][0], t[-1][1]] for t in trips])
    km = KMeans(n_clusters=n_clusters, random_state=config.SEED, n_init=10)
    km.fit(endpoints)
    labels = km.labels_.tolist()
    return labels, km.cluster_centers_


def pad_or_truncate(seq, max_len, feat_dim):
    """Pad/truncate feature sequence to max_len x feat_dim (Section 3.3)."""
    L = seq.shape[0]
    if L >= max_len:
        return seq[:max_len]
    pad = np.zeros((max_len - L, feat_dim), dtype=np.float32)
    return np.concatenate([seq, pad], axis=0)


# ============================================================
# GeoLife Parser
# ============================================================

def parse_geolife(raw_dir):
    """
    Parse Microsoft GeoLife dataset from .plt files.
    Returns: dict user_id -> list of (lat, lon, timestamp_unix)
    """
    user_data = {}
    data_dir = os.path.join(raw_dir, "Data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"GeoLife Data/ folder not found at {data_dir}. "
            "Please download and extract the dataset first."
        )
    for user_id in sorted(os.listdir(data_dir)):
        traj_dir = os.path.join(data_dir, user_id, "Trajectory")
        if not os.path.isdir(traj_dir):
            continue
        points = []
        for fname in os.listdir(traj_dir):
            if not fname.endswith(".plt"):
                continue
            fpath = os.path.join(traj_dir, fname)
            with open(fpath, "r") as f:
                lines = f.readlines()[6:]   # skip 6-line header
            for line in lines:
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue
                lat, lon = float(parts[0]), float(parts[1])
                date_str = parts[5] + " " + parts[6]
                try:
                    dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
                    ts = dt.timestamp()
                    points.append((lat, lon, ts))
                except ValueError:
                    continue
        if points:
            points.sort(key=lambda x: x[2])
            user_data[user_id] = points
    print(f"GeoLife: {len(user_data)} users parsed.")
    return user_data


# ============================================================
# T-Drive Parser
# ============================================================

def parse_tdrive(raw_dir):
    """
    Parse Microsoft T-Drive Beijing Taxi dataset.
    Each file: taxi_id, timestamp, longitude, latitude
    Returns: dict taxi_id -> list of (lat, lon, timestamp_unix)
    """
    taxi_dir = os.path.join(raw_dir, "taxi_log_2008_by_id")
    if not os.path.isdir(taxi_dir):
        raise FileNotFoundError(
            f"T-Drive taxi_log_2008_by_id/ folder not found at {taxi_dir}. "
            "Please download and extract the dataset first."
        )
    taxi_data = {}
    for fname in sorted(os.listdir(taxi_dir)):
        if not fname.endswith(".txt"):
            continue
        taxi_id = fname.replace(".txt", "")
        fpath = os.path.join(taxi_dir, fname)
        points = []
        with open(fpath, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                try:
                    dt = datetime.strptime(parts[1], "%Y-%m-%d %H:%M:%S")
                    ts = dt.timestamp()
                    lon = float(parts[2])
                    lat = float(parts[3])
                    points.append((lat, lon, ts))
                except ValueError:
                    continue
        if points:
            points.sort(key=lambda x: x[2])
            taxi_data[taxi_id] = points
    print(f"T-Drive: {len(taxi_data)} taxis parsed.")
    return taxi_data


# ============================================================
# Full Preprocessing Pipeline
# ============================================================

def preprocess_dataset(dataset_name="geolife"):
    """
    Full preprocessing pipeline as described in Section 4.
    Saves processed data to config.GEOLIFE_PROCESSED or TDRIVE_PROCESSED.
    """
    if dataset_name == "geolife":
        raw_dir = config.GEOLIFE_RAW_DIR
        out_path = config.GEOLIFE_PROCESSED
        user_data = parse_geolife(raw_dir)
    elif dataset_name == "tdrive":
        raw_dir = config.TDRIVE_RAW_DIR
        out_path = config.TDRIVE_PROCESSED
        user_data = parse_tdrive(raw_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Collect all points for bounding box statistics
    all_lats = [p[0] for pts in user_data.values() for p in pts]
    all_lons = [p[1] for pts in user_data.values() for p in pts]
    bbox = (np.mean(all_lats), np.std(all_lats),
            np.mean(all_lons), np.std(all_lons))

    # Per-user trip segmentation and feature extraction
    client_samples = {}
    all_trips_for_labeling = []
    trip_owner = []

    for uid, points in user_data.items():
        trips = segment_trips(points, stop_minutes=config.STOP_DURATION_THRESHOLD_MIN)
        client_samples[uid] = trips
        all_trips_for_labeling.extend(trips)
        trip_owner.extend([uid] * len(trips))

    print(f"Total trips extracted: {len(all_trips_for_labeling)}")

    # Cluster end-points to get destination labels (10 classes + 1 other)
    labels, cluster_centers = assign_destination_labels(all_trips_for_labeling, n_clusters=10)

    # Build feature arrays per client
    processed_clients = {}
    label_idx = 0
    for uid, trips in client_samples.items():
        client_feats = []
        client_labels = []
        for trip in trips:
            raw_feats = extract_features(trip)
            padded = pad_or_truncate(raw_feats, config.MAX_SEQ_LEN, raw_feats.shape[1])
            # Normalize lat/lon columns (0 and 1)
            padded[:, 0] = (padded[:, 0] - bbox[0]) / (bbox[1] + 1e-8)
            padded[:, 1] = (padded[:, 1] - bbox[2]) / (bbox[3] + 1e-8)
            client_feats.append(padded)
            client_labels.append(labels[label_idx])
            label_idx += 1
        if client_feats:
            processed_clients[uid] = {
                "features": client_feats,
                "labels": client_labels
            }

    print(f"Processed {len(processed_clients)} clients.")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({
            "clients": processed_clients,
            "bbox": bbox,
            "cluster_centers": cluster_centers,
            "dataset": dataset_name
        }, f)
    print(f"Saved processed data to {out_path}")
    return processed_clients, bbox


def load_processed(dataset_name="geolife"):
    path = config.GEOLIFE_PROCESSED if dataset_name == "geolife" else config.TDRIVE_PROCESSED
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            f"Run preprocess_dataset('{dataset_name}') first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["clients"], data["bbox"]


# ============================================================
# PyTorch Dataset
# ============================================================

class TrajectoryDataset(Dataset):
    """
    PyTorch Dataset for trajectory sequences.
    Section 3.3: input is a padded sequence of shape (MAX_SEQ_LEN, feat_dim).
    """
    def __init__(self, features, labels):
        self.features = [torch.tensor(f, dtype=torch.float32) for f in features]
        self.labels   = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def client_train_test_split(client_data, train_ratio=config.TRAIN_RATIO):
    """
    Time-based 80/20 split per client (Section 4).
    Sequences are already sorted by time via trip segmentation order.
    """
    client_loaders = {}
    for uid, data in client_data.items():
        feats  = data["features"]
        labels = data["labels"]
        n      = len(feats)
        if n < 2:
            continue
        split  = int(n * train_ratio)
        train_ds = TrajectoryDataset(feats[:split], labels[:split])
        test_ds  = TrajectoryDataset(feats[split:], labels[split:])
        client_loaders[uid] = {
            "train": DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True),
            "test":  DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False)
        }
    return client_loaders


# ============================================================
# Federated Client Sampler
# ============================================================

def sample_clients(client_ids, round_num):
    """
    Randomly sample 60-90% of clients per round (Section 4 / Table 2).
    """
    lo, hi = config.PARTICIPATION_RATE
    rate = random.uniform(lo, hi)
    k = max(1, int(len(client_ids) * rate))
    return random.sample(client_ids, k)


# ============================================================
# Dirichlet Non-IID Partitioning (Section 4 robustness eval)
# ============================================================

def dirichlet_partition(all_features, all_labels, num_clients, alpha=config.DIRICHLET_ALPHA):
    """
    Partition data across clients using Dirichlet(alpha) distribution
    to simulate non-IID heterogeneity (Section 4).
    """
    n = len(all_labels)
    classes = list(set(all_labels))
    class_indices = {c: np.where(np.array(all_labels) == c)[0] for c in classes}
    client_indices = defaultdict(list)

    for c, idxs in class_indices.items():
        np.random.shuffle(idxs)
        proportions = np.random.dirichlet([alpha] * num_clients)
        splits = (np.cumsum(proportions) * len(idxs)).astype(int)[:-1]
        for i, part in enumerate(np.split(idxs, splits)):
            client_indices[i].extend(part.tolist())

    partitioned = {}
    for i in range(num_clients):
        idxs = client_indices[i]
        if not idxs:
            continue
        partitioned[f"client_{i:03d}"] = {
            "features": [all_features[j] for j in idxs],
            "labels":   [all_labels[j]   for j in idxs]
        }
    return partitioned


if __name__ == "__main__":
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else "geolife"
    download_geolife_instructions()
    download_tdrive_instructions()
    print(f"\nTo preprocess: call preprocess_dataset('{ds}') after placing raw data.")
