"""
download_data.py
TrajectoryGuard: Dataset download helper and setup instructions.

Both GeoLife and T-Drive are provided by Microsoft Research Asia
and require manual download from official pages.
"""

import os
import sys

GEOLIFE_URL = "https://www.microsoft.com/en-us/download/details.aspx?id=52367"
TDRIVE_URL  = "https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/"

DATA_DIR     = os.path.dirname(os.path.abspath(__file__))
GEOLIFE_DIR  = os.path.join(DATA_DIR, "geolife_raw")
TDRIVE_DIR   = os.path.join(DATA_DIR, "tdrive_raw")

def print_instructions():
    print("=" * 65)
    print("  TrajectoryGuard - Dataset Download Instructions")
    print("=" * 65)

    print("\n--- DATASET 1: GeoLife GPS Trajectories ---")
    print(f"  URL: {GEOLIFE_URL}")
    print("  Steps:")
    print("    1. Visit the URL and click 'Download'")
    print("    2. Download 'GeoLifeTrajectories1.3.zip' (~300 MB)")
    print("    3. Extract into this folder:")
    print(f"       {GEOLIFE_DIR}/")
    print("    4. Expected structure after extraction:")
    print(f"       {GEOLIFE_DIR}/Data/000/Trajectory/*.plt")
    print(f"       {GEOLIFE_DIR}/Data/001/Trajectory/*.plt")
    print("       ...")
    print("  Paper description (Table 1):")
    print("    - 182 users, 17,621 trajectories, 1.2M+ km, 2007-2009")

    print("\n--- DATASET 2: T-Drive Beijing Taxi Trajectories ---")
    print(f"  URL: {TDRIVE_URL}")
    print("  Steps:")
    print("    1. Visit the URL and download the dataset")
    print("    2. Extract into this folder:")
    print(f"       {TDRIVE_DIR}/")
    print("    3. Expected structure after extraction:")
    print(f"       {TDRIVE_DIR}/taxi_log_2008_by_id/1.txt")
    print(f"       {TDRIVE_DIR}/taxi_log_2008_by_id/2.txt")
    print("       ...")
    print("  Paper description (Table 1):")
    print("    - 10,357 taxis, ~15M GPS points, ~9M km, Feb 2-8 2008")
    print("    - Format per line: taxi_id, timestamp, longitude, latitude")

    print("\n--- AFTER DOWNLOAD ---")
    print("  Run preprocessing:")
    print("    cd ..")
    print("    python dataset.py geolife")
    print("    python dataset.py tdrive")
    print("  Then train:")
    print("    python train.py geolife")
    print("=" * 65)

    # Create placeholder dirs
    os.makedirs(GEOLIFE_DIR, exist_ok=True)
    os.makedirs(TDRIVE_DIR,  exist_ok=True)
    print(f"\nPlaceholder directories created:")
    print(f"  {GEOLIFE_DIR}")
    print(f"  {TDRIVE_DIR}")

if __name__ == "__main__":
    print_instructions()
