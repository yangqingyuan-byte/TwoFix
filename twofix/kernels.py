"""Random convolution kernels."""
import math

import torch
import torch.nn.functional as F


class RandomKernels:
    """The feature of a kernel is the proportion of its output that lies above a bias."""

    def __init__(self, x_first, n_kernels, seed, length=9, device="cuda"):
        generator = torch.Generator().manual_seed(seed)
        self.device, self.length = device, length
        x = torch.as_tensor(x_first, dtype=torch.float32, device=device)
        n_series, n_steps, n_variables = x.shape
        self.scale = x.reshape(-1, n_variables).std(0).clamp_min(1e-6)

        n_dilations = max(0, math.floor(math.log2((n_steps - 1) / (length - 1)))) + 1
        self.groups = []
        for j in range(n_dilations):
            dilation = 2 ** j
            n = n_kernels // n_dilations + (j < n_kernels % n_dilations)
            rows = torch.arange(n)
            weight = torch.randn(n, n_variables, length, generator=generator)
            used = torch.rand(n, n_variables, generator=generator) < min(1.0, 3 / n_variables)
            used[rows, torch.randint(0, n_variables, (n,), generator=generator)] = True
            weight = weight * used[:, :, None]
            weight = (weight - weight.mean(2, keepdim=True) * used[:, :, None]).to(device)

            # bias of kernel i: a random quantile of its output on one random series
            series = torch.randint(0, n_series, (n,), generator=generator)
            level = 0.1 + 0.8 * torch.rand(n, generator=generator).to(device)
            output = self._convolve((x[series] / self.scale).transpose(1, 2), weight, dilation)[rows, rows]
            bias = torch.stack([torch.quantile(output[i], level[i]) for i in range(n)])
            self.groups.append((weight, bias, dilation))

    def _convolve(self, x, weight, dilation):
        return F.conv1d(x, weight, dilation=dilation, padding=dilation * (self.length - 1) // 2)

    @torch.no_grad()
    def features(self, x, batch_size=512):
        parts = []
        for i in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[i:i + batch_size], dtype=torch.float32, device=self.device)
            batch = (batch / self.scale).transpose(1, 2)
            parts.append(torch.cat([
                (self._convolve(batch, weight, dilation) > bias[None, :, None]).float().mean(-1)
                for weight, bias, dilation in self.groups], 1))
        return torch.cat(parts).double()
