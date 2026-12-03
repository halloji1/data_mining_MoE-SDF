"""Download the five README samples, or the independent Thingi10K confirmation mesh.

Raw mesh files stay in the git-ignored ``data/test_cases`` directory. Thingi10K
models have individual licenses; see the dataset metadata before redistributing.
"""

import argparse
import hashlib
import os
import tempfile
import urllib.request

import numpy as np


SAMPLE_IDS = ("100026", "100027", "100028", "100037", "100075")
REVISION = "2d5d3b2f3cd3711028ad75b12788c13b25559ec6"
BASE_URL = f"https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/{REVISION}/npz"
# Smallest numeric ID above 100075 with 100–1500 faces, one component, closed
# surface, solid=1, zero self-intersections, and a CC BY or CC BY-SA license.
CONFIRMATION_ID = "100077"
CONFIRMATION_SHA256 = "feda05466a68d8f6671fbe87da5e03a9a444672557a16351fe3edcc6fc5d16ac"


def download_sample(file_id, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    destination = os.path.join(output_dir, f"{file_id}.npz")
    url = f"{BASE_URL}/{file_id}.npz"
    request = urllib.request.Request(url, headers={"User-Agent": "MoE-SDF-course-project/1.0"})
    temp_path = None
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        if file_id == CONFIRMATION_ID and hashlib.sha256(payload).hexdigest() != CONFIRMATION_SHA256:
            raise ValueError(f"{file_id}: checksum differs from the selected confirmation mesh")
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".npz", delete=False) as temp_file:
            temp_file.write(payload)
            temp_path = temp_file.name
        with np.load(temp_path, allow_pickle=False) as arrays:
            missing = {"vertices", "facets"} - set(arrays.files)
            if missing:
                raise ValueError(f"{file_id}: NPZ is missing arrays {sorted(missing)}")
            if arrays["vertices"].ndim != 2 or arrays["vertices"].shape[1] != 3:
                raise ValueError(f"{file_id}: vertices must have shape [V, 3]")
            if arrays["facets"].ndim != 2 or arrays["facets"].shape[1] != 3:
                raise ValueError(f"{file_id}: facets must have shape [F, 3]")
        os.replace(temp_path, destination)
        temp_path = None
        print(f"{file_id}: saved {len(payload):,} bytes to {destination}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/test_cases")
    parser.add_argument("--confirmation-only", action="store_true",
                        help="download the independently selected mesh 100077")
    args = parser.parse_args()
    for file_id in ((CONFIRMATION_ID,) if args.confirmation_only else SAMPLE_IDS):
        download_sample(file_id, args.output_dir)


if __name__ == "__main__":
    main()
