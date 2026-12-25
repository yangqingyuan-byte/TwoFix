"""Regularised discriminant analysis (Friedman, 1989)."""
import torch


class ClassStatistics:
    """
    power: exponent of the signed power transform of the features
    alpha: shrinkage towards a multiple of the identity
    beta:  mixing with the average covariance; with beta = 1 only this average is kept
    gamma: weight of the log-determinant
    """

    def __init__(self, power, alpha, beta, gamma):
        self.power, self.alpha, self.beta, self.gamma = power, alpha, beta, gamma
        self.means, self.covariances = [], []

    def _transform(self, f):
        return f if self.power == 1 else f.sign() * f.abs() ** self.power

    @torch.no_grad()
    def add_class(self, f):
        z = self._transform(f)
        mean = z.mean(0)
        h = z - mean
        covariance = h.T @ h / len(z)
        self.means.append(mean)
        if self.beta == 1 and self.covariances:
            self.covariances[0] += (covariance - self.covariances[0]) / len(self.means)
        else:
            self.covariances.append(covariance)

    @torch.no_grad()
    def scores(self, f):
        """Scores of all classes seen so far, shape (series, classes)."""
        average = sum(self.covariances) / len(self.covariances)
        scale = average.diagonal().clamp_min(0).sqrt()
        scale = scale.clamp_min(0.01 * scale.median())
        z = self._transform(f) / scale
        identity = torch.eye(len(scale), dtype=z.dtype, device=z.device)

        out, factor, half_logdet = [], None, None
        for c, mean in enumerate(self.means):
            if factor is None or self.beta < 1:
                own = self.covariances[c]
                s = ((1 - self.beta) * own + self.beta * average) / scale[:, None] / scale
                s = (1 - self.alpha) * s + self.alpha * s.diagonal().mean() * identity
                factor = torch.linalg.cholesky(s)
                half_logdet = factor.diagonal().log().sum()
            h = torch.linalg.solve_triangular(factor, (z - mean / scale).T, upper=False)
            out.append(-0.5 * (h ** 2).sum(0) - self.gamma * half_logdet)
        return torch.stack(out, 1)

    def size(self):
        """Number of stored values; covariances are symmetric."""
        d = len(self.means[0])
        return len(self.means) * d + len(self.covariances) * d * (d + 1) // 2
