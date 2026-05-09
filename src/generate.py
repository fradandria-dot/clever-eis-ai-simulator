"""
Generate synthetic daily consumption profiles from the trained CVAE model.
Uses per-class mean/std (class_info.pkl) for inverse transform.
"""
import pickle
from pathlib import Path

import numpy as np
import torch

from train import CVAE_LSTM, LATENT_DIM, N_CONDITIONS, SEQ_LEN

PROC_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "generated"

N_SAMPLES_PER_PROFILE = 500
LABELS = ["low", "medium", "high"]


def load_model(device: torch.device) -> CVAE_LSTM:
    model = CVAE_LSTM().to(device)
    path = MODEL_DIR / "cvae_final.pt"
    if not path.exists():
        path = MODEL_DIR / "cvae_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"No trained model found in {MODEL_DIR}")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded model from {path}")
    return model


def load_class_info():
    with open(PROC_DIR / "class_info.pkl", "rb") as f:
        return pickle.load(f)


@torch.no_grad()
def generate_samples(model, device, n_per_profile: int) -> dict:
    results = {}
    for label_idx, label in enumerate(LABELS):
        cond = torch.full((n_per_profile,), label_idx, dtype=torch.long, device=device)
        z = torch.randn(n_per_profile, LATENT_DIM, device=device)
        samples = model.decode(z, cond)
        samples = samples.cpu().numpy().squeeze(-1)
        results[label] = samples
        print(f"Generated {n_per_profile} daily profiles for '{label}'")
    return results


def inverse_transform(results: dict, class_info: dict) -> dict:
    """Inverse transform using per-class mean/std."""
    inv = {}
    for li, label in enumerate(LABELS):
        mean_w = class_info[li]["mean"]
        std_w = class_info[li]["std"]
        inv[label] = results[label] * std_w + mean_w
        inv[label] = np.maximum(inv[label], 0)
    return inv


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(device)
    class_info = load_class_info()

    raw_results = generate_samples(model, device, N_SAMPLES_PER_PROFILE)
    results = inverse_transform(raw_results, class_info)

    hours = [f"h{i:02d}" for i in range(SEQ_LEN)]
    for label, samples in results.items():
        df = np.column_stack([np.arange(len(samples)), samples])
        header = "sample_id," + ",".join(hours)
        path = OUT_DIR / f"profiles_{label}.csv"
        np.savetxt(path, df, delimiter=",", header=header, comments="", fmt="%.2f")
        print(f"Saved {path} ({len(samples)} profiles)")

    means = {}
    for label in LABELS:
        means[label] = results[label].mean(axis=0)
    hours_arr = np.arange(SEQ_LEN)
    mean_table = np.column_stack([hours_arr] + [means[l] for l in LABELS])
    header = "hour," + ",".join(LABELS)
    np.savetxt(OUT_DIR / "mean_patterns.csv", mean_table,
               delimiter=",", header=header, comments="", fmt="%.2f")
    print(f"Saved {OUT_DIR / 'mean_patterns.csv'}")

    print("\n--- Summary ---")
    for label in LABELS:
        data = results[label]
        print(f"{label:>8s}: mean={data.mean():7.1f} W  "
              f"peak={data.max(axis=1).mean():7.1f} W  "
              f"daily_kWh={data.sum(axis=1).mean()/1000:5.2f} kWh")


if __name__ == "__main__":
    main()
