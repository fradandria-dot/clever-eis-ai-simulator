# Clever EIS — AI Electricity Consumption Simulator

Generates synthetic 24-hour electricity consumption profiles using a Conditional VAE + LSTM, trained on the [UCI Electricity Load Diagrams](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) dataset (370 Portuguese consumers, 2011–2014).

## Quick Start

```bash
docker compose up -d
```

Wait for training to complete (30 epochs ~20–30 min), then open http://localhost:8050.

## Architecture

```
UCI dataset (370 consumers)
        ↓
   download_data.py   — downloads 678 MB (once)
        ↓
   preprocess.py      — per-consumer normalization, class profiling
        ↓
   train.py           — CVAE + LSTM (latent_dim=8, hidden=64)
        ↓
   generate.py        — creates synthetic daily profiles
        ↓
   app.py             — Streamlit dashboard
```

## Model

- **Encoder**: Bidirectional LSTM → mean + logvar
- **Latent space**: 8-dimensional
- **Decoder**: LSTM conditioned on profile class (low/medium/high)
- **Normalization**: Each consumer normalized by its own mean/std (not global)
- **Data**: 50% of sequences used (~206K), 30 epochs

## Results

| Profile | MAE | Max hourly error | Daily kWh (real vs syn) |
|---------|-----|-----------------|------------------------|
| Low     | 1.7%  | 3.7%  | 1,267 vs 1,268 |
| Medium  | 1.0%  | 6.2%  | 3,611 vs 3,683 |
| High    | 0.9%  | 3.8%  | 39,363 vs 41,567 |

See [ESTUDIO.md](ESTUDIO.md) for full analysis.

## Data

Downloaded automatically on first run to a Docker volume (`ai_sim_data`). No manual setup needed.

## License

Model code: MIT.  
Dataset: [CC BY 4.0](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014).
