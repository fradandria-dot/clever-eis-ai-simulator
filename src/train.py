"""
Train a Conditional Variational Autoencoder (CVAE) with LSTM
on per-consumer normalized hourly electricity consumption data.

Architecture:
  Encoder: LSTM → mean + log_var (latent dim)
  Decoder: latent + condition → LSTM → 24-hour output
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

PROC_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Model hyperparams (hardcoded — env vars ignored to avoid stale overrides)
LATENT_DIM = 8
HIDDEN_DIM = 64
SEQ_LEN = 24
N_CONDITIONS = 3

# Training hyperparams
NUM_EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
BETA = 0.5
DATA_FRACTION = 0.5


class CVAE_LSTM(nn.Module):
    def __init__(self, input_dim=1, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM, n_conditions=N_CONDITIONS):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_embed = nn.Embedding(n_conditions, 4)

        self.encoder_lstm = nn.LSTM(input_dim + 4, hidden_dim, batch_first=True, bidirectional=True)
        self.encoder_mean = nn.Linear(hidden_dim * 2, latent_dim)
        self.encoder_logvar = nn.Linear(hidden_dim * 2, latent_dim)

        self.decoder_input = nn.Linear(latent_dim + 4, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.decoder_proj = nn.Linear(1 + 4, hidden_dim)
        self.decoder_output = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, cond):
        c = self.cond_embed(cond)
        c_exp = c.unsqueeze(1).expand(-1, x.size(1), -1)
        xc = torch.cat([x, c_exp], dim=-1)
        lstm_out, _ = self.encoder_lstm(xc)
        h = lstm_out[:, -1, :]
        mu = self.encoder_mean(h)
        logvar = self.encoder_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond):
        c = self.cond_embed(cond)
        zc = torch.cat([z, c], dim=-1)
        h0 = self.decoder_input(zc).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        c_exp = c.unsqueeze(1).expand(-1, SEQ_LEN, -1)
        power_in = torch.zeros(z.size(0), SEQ_LEN, 1, device=z.device)
        dec_in = torch.cat([power_in, c_exp], dim=-1)
        dec_in = self.decoder_proj(dec_in)
        lstm_out, _ = self.decoder_lstm(dec_in, (h0, c0))
        out = self.decoder_output(lstm_out)
        return out

    def forward(self, x, cond):
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z, cond)
        return x_recon, mu, logvar


def loss_fn(x_recon, x, mu, logvar, beta=BETA):
    recon_loss = F.mse_loss(x_recon, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss, recon_loss.item(), kl_loss.item()


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = total_recon = total_kl = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        x_recon, mu, logvar = model(xb, yb)
        loss, rl, kl = loss_fn(x_recon, xb, mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_recon += rl
        total_kl += kl
    n = len(loader.dataset)
    return total_loss / n, total_recon / n, total_kl / n


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total_loss = total_recon = total_kl = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        x_recon, mu, logvar = model(xb, yb)
        loss, rl, kl = loss_fn(x_recon, xb, mu, logvar)
        total_loss += loss.item()
        total_recon += rl
        total_kl += kl
    n = len(loader.dataset)
    return total_loss / n, total_recon / n, total_kl / n


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    X = np.load(PROC_DIR / "X.npy").astype(np.float32)
    y = np.load(PROC_DIR / "y.npy").astype(np.int64)
    print(f"Total sequences: {X.shape[0]}")

    if DATA_FRACTION < 1.0:
        n_keep = max(1, int(len(X) * DATA_FRACTION))
        idx = np.random.RandomState(RANDOM_SEED).choice(len(X), n_keep, replace=False)
        X = X[idx]
        y = y[idx]
        print(f"Subsampled to {len(X)} sequences (DATA_FRACTION={DATA_FRACTION})")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = CVAE_LSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    best_val_loss = float("inf")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_recon, train_kl = train_epoch(model, train_loader, optimizer, device)
        val_loss, val_recon, val_kl = eval_epoch(model, val_loader, device)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_DIR / "cvae_best.pt")

        if epoch % 5 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:3d}/{NUM_EPOCHS}  "
                f"Train: {train_loss:.4f} (recon={train_recon:.4f}, kl={train_kl:.4f})  "
                f"Val: {val_loss:.4f} (recon={val_recon:.4f}, kl={val_kl:.4f})  "
                f"LR: {lr_now:.2e}"
            )

    torch.save(model.state_dict(), MODEL_DIR / "cvae_final.pt")
    print(f"Done. Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to {MODEL_DIR / 'cvae_final.pt'}")


if __name__ == "__main__":
    main()
