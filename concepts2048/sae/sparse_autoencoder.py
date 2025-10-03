from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.relu(self.encoder(x))
        recon = self.decoder(hidden)
        return hidden, recon

    def encode(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(x.astype(np.float32))
            hidden = torch.relu(self.encoder(tensor))
        return hidden.numpy()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "model.pt")

    def load_state(self, directory: Path) -> None:
        state = torch.load(directory / "model.pt", map_location="cpu")
        self.load_state_dict(state)


@dataclass
class SAETrainingResult:
    model: SparseAutoencoder
    history: Dict[str, float]
    feature_activations: np.ndarray

    def save_metadata(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / "metadata.npz",
            **{k: np.array(v, dtype=np.float32) for k, v in self.history.items()},
        )
        np.save(directory / "feature_activations.npy", self.feature_activations)


def train_sae(
    latents: np.ndarray,
    input_dim: int,
    hidden_dim: int,
    l1_lambda: float,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    seed: int,
) -> SAETrainingResult:
    set_torch_seed(seed)
    model = SparseAutoencoder(input_dim, hidden_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    dataset = TensorDataset(torch.from_numpy(latents.astype(np.float32)))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    mse_loss = nn.MSELoss()
    total_steps = 0
    for _ in range(epochs):
        for (batch,) in dataloader:
            optimiser.zero_grad()
            hidden, recon = model(batch)
            loss_recon = mse_loss(recon, batch)
            loss_sparse = hidden.abs().mean()
            loss = loss_recon + l1_lambda * loss_sparse
            loss.backward()
            optimiser.step()
            total_steps += 1
    with torch.no_grad():
        tensor_latents = torch.from_numpy(latents.astype(np.float32))
        hidden, recon = model(tensor_latents)
        mse = nn.functional.mse_loss(recon, tensor_latents).item()
        sparsity = (hidden > 1e-5).float().mean().item()
    history = {"mse": mse, "sparsity": sparsity, "steps": float(total_steps)}
    feature_activations = hidden.numpy()
    return SAETrainingResult(model=model, history=history, feature_activations=feature_activations)


__all__ = ["SparseAutoencoder", "train_sae", "SAETrainingResult"]
