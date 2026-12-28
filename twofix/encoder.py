"""Convolutional encoder and its training."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM = 128


class Encoder(nn.Module):
    def __init__(self, n_variables, width=64, dropout=0.0, layer_norm=False):
        super().__init__()
        self.input_norm = nn.LayerNorm(n_variables, elementwise_affine=False) if layer_norm else nn.Identity()
        channels = [n_variables, width, 2 * width, 4 * width, FEATURE_DIM]
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.BatchNorm1d(c_out),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            )
            for c_in, c_out in zip(channels, channels[1:])
        )

    def block_means(self, x, include_std=False):
        """Per-block means and optional deviations for input (batch, time, variables)."""
        h = self.input_norm(x).transpose(1, 2)
        means, deviations = [], []
        for block in self.blocks:
            h = block(h)
            means.append(h.mean(-1))
            if include_std:
                deviations.append(h.std(-1))
        return means + deviations

    def forward(self, x):
        return self.block_means(x)[-1]

    @torch.no_grad()
    def features(self, x, batch_size=512, include_std=False):
        """Block means, optionally followed by all temporal standard deviations."""
        device = next(self.parameters()).device
        parts = []
        for i in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[i:i + batch_size], dtype=torch.float32, device=device)
            parts.append(torch.cat(self.block_means(batch, include_std), 1))
        return torch.cat(parts).double()


def versions(x, n):
    """n = 4: the series, its time reversal, its negation, and both. n = 8: the same with the two halves swapped."""
    out = [x, x.flip(1), -x, -x.flip(1)]
    if n == 8:
        half = x.shape[1] // 2
        out += [torch.cat([v[:, half:], v[:, :half]], 1) for v in out]
    return torch.cat(out)


def distort(x):
    """Random scale per variable, noise, and a random crop that is stretched back to the original length."""
    n, length, n_variables = x.shape
    std = x.std(1, keepdim=True)
    scale = 1 + 0.2 * torch.randn(n, 1, n_variables, device=x.device)
    x = x * scale + 0.1 * std * torch.randn_like(x)
    size = int(length * (0.6 + 0.4 * torch.rand(1).item()))
    start = int(torch.randint(0, length - size + 1, (1,)))
    crop = x[:, start:start + size].transpose(1, 2)
    return F.interpolate(crop, size=length, mode="linear", align_corners=False).transpose(1, 2)


def contrastive_loss(a, b, temperature):
    """NT-Xent loss (Chen et al., 2020)."""
    z = F.normalize(torch.cat([a, b]), dim=1)
    similarity = z @ z.T / temperature
    similarity.fill_diagonal_(-1e9)
    n = len(a)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(similarity, target)


def train_encoder(task, cfg, device="cuda", max_epochs=300, patience=60, batch_size=64):
    """Returns the encoder with the lowest validation loss and the number of epochs."""
    x = torch.as_tensor(task.x_train, dtype=torch.float32, device=device)
    y = torch.as_tensor(task.y_train, dtype=torch.long, device=device)
    x_val = torch.as_tensor(task.x_val, dtype=torch.float32, device=device)
    y_val = torch.as_tensor(task.y_val, dtype=torch.long, device=device)

    n_versions = cfg["versions"]
    encoder = Encoder(x.shape[2], cfg["width"], cfg["dropout"], cfg["layer_norm"])
    head = nn.Linear(FEATURE_DIM, 2 * n_versions)
    projection = nn.Sequential(nn.Linear(FEATURE_DIM, 128), nn.ReLU(), nn.Linear(128, 64))
    model = nn.ModuleList([encoder, head, projection]).to(device)

    def loss_of(a, b):
        target = torch.cat([b * n_versions + i for i in range(n_versions)])
        loss = F.cross_entropy(head(encoder(versions(a, n_versions))), target)
        first = projection(encoder(distort(a)))
        second = projection(encoder(distort(a)))
        return loss + contrastive_loss(first, second, cfg["temperature"])

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = None
    if cfg["schedule"] == "onecycle":
        steps = -(-len(x) // batch_size)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg["lr"], steps_per_epoch=steps, epochs=max_epochs)

    best_loss, best_state, waited = float("inf"), None, 0
    for epoch in range(max_epochs):
        if cfg["schedule"] == "step" and epoch == 15:
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] / 10
        model.train()
        order = torch.randperm(len(x), device=device)
        for i in range(0, len(x), batch_size):
            index = order[i:i + batch_size]
            if len(index) < 4:
                continue
            optimizer.zero_grad()
            loss_of(x[index], y[index]).backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = np.mean([loss_of(x_val[i:i + 256], y_val[i:i + 256]).item() for i in range(0, len(x_val), 256)])
        if val_loss < best_loss:
            best_loss, best_state, waited = val_loss, copy.deepcopy(encoder.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break

    encoder.load_state_dict(best_state)
    encoder.eval().requires_grad_(False)
    return encoder, epoch + 1
