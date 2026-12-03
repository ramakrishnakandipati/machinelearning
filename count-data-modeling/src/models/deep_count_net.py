"""PyTorch Deep Count Network with NB / ZINB likelihoods."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

from src.data.features import FeatureSet
from src.models.distributions import CountDistribution
from src.models.glm_baselines import CountModel
from src.utils.device import get_device, set_seed

ALPHA_FLOOR = 1e-4


def nb_log_prob(y: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Vectorised NB2 log probability."""
    r = 1.0 / alpha
    log_r_mu = torch.log(r + mu)
    return (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1.0)
            + r * (torch.log(r) - log_r_mu) + y * (torch.log(mu.clamp_min(1e-10)) - log_r_mu))


def nb_nll_loss(y: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Mean negative binomial negative log-likelihood."""
    return -nb_log_prob(y, mu, alpha).mean()


def zinb_nll_loss(y: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor,
                  gate_logit: torch.Tensor) -> torch.Tensor:
    """Mean zero-inflated NB negative log-likelihood, stable in logit space."""
    log_pi = F.logsigmoid(gate_logit)
    log_not_pi = F.logsigmoid(-gate_logit)
    log_nb = nb_log_prob(y, mu, alpha)
    zero = torch.logaddexp(log_pi, log_not_pi + log_nb)
    return -torch.where(y == 0, zero, log_not_pi + log_nb).mean()


class ResidualBlock(nn.Module):
    """Pre-norm two-layer residual block."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DeepNBNet(nn.Module):
    """Residual tabular network with entity embeddings and count heads."""

    def __init__(self, n_numeric: int, cardinalities: list[int], hidden_dim: int = 96,
                 n_blocks: int = 3, dropout: float = 0.1, zero_inflated: bool = False) -> None:
        super().__init__()
        dims = [min(16, (card + 1) // 2 + 1) for card in cardinalities]
        self.embeddings = nn.ModuleList(nn.Embedding(c, d) for c, d in zip(cardinalities, dims))
        self.stem = nn.Linear(n_numeric + sum(dims), hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.alpha_head = nn.Linear(hidden_dim, 1)
        self.pi_head = nn.Linear(hidden_dim, 1) if zero_inflated else None
        for head in (self.mu_head, self.alpha_head, self.pi_head):
            if head is not None:
                nn.init.normal_(head.weight, std=0.01)
                nn.init.zeros_(head.bias)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor,
                log_exposure: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return mean ``mu``, dispersion ``alpha`` and the zero-gate logit (or None)."""
        embedded = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        hidden = self.norm(self.blocks(self.stem(torch.cat([x_num, *embedded], dim=1))))
        # Heads are evaluated in float32 so the likelihood stays stable under autocast.
        log_mu = log_exposure + self.mu_head(hidden).squeeze(1).float()
        mu = torch.exp(log_mu.clamp(-20.0, 16.0))
        alpha = F.softplus(self.alpha_head(hidden).squeeze(1).float()) + ALPHA_FLOOR
        gate = self.pi_head(hidden).squeeze(1).float() if self.pi_head is not None else None
        return mu, alpha, gate


class DeepCountModel(CountModel):
    """Training and inference wrapper around :class:`DeepNBNet`."""

    name = "pytorch_deep_nb"

    def __init__(self, cardinalities: list[int], cfg: dict[str, Any], zero_inflated: bool = False,
                 seed: int = 42) -> None:
        self.cardinalities = cardinalities
        self.cfg = cfg
        self.zero_inflated = zero_inflated
        self.seed = seed
        self.net: DeepNBNet | None = None
        self.history_: list[dict[str, float]] = []

    def _build(self, n_numeric: int) -> DeepNBNet:
        return DeepNBNet(n_numeric, self.cardinalities, self.cfg["hidden_dim"], self.cfg["n_blocks"],
                         self.cfg["dropout"], self.zero_inflated)

    @staticmethod
    def _tensors(data: FeatureSet) -> list[torch.Tensor]:
        tensors = [torch.from_numpy(np.ascontiguousarray(data.x_num)).float(),
                   torch.from_numpy(np.ascontiguousarray(data.x_cat)).long(),
                   torch.from_numpy(data.offset).float()]
        if data.y is not None:
            tensors.append(torch.from_numpy(data.y).float())
        return tensors

    def _loss(self, y: torch.Tensor, outputs: tuple) -> torch.Tensor:
        mu, alpha, gate = outputs
        return nb_nll_loss(y, mu, alpha) if gate is None else zinb_nll_loss(y, mu, alpha, gate)

    def fit(self, train: FeatureSet, val: FeatureSet | None = None) -> "DeepCountModel":
        set_seed(self.seed)
        device = get_device()
        cuda = device.type == "cuda"
        self.device = device.type
        self.net = self._build(train.x_num.shape[1]).to(device)
        with torch.no_grad():
            self.net.mu_head.bias.fill_(float(np.log(max(train.y.sum(), 1.0) / np.exp(train.offset).sum())))

        dataset = TensorDataset(*self._tensors(train))
        sampler = BatchSampler(RandomSampler(dataset), self.cfg["batch_size"], drop_last=False)
        loader = DataLoader(dataset, sampler=sampler, batch_size=None, pin_memory=cuda)
        validation = [t.to(device) for t in self._tensors(val)] if val is not None else None
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["learning_rate"],
                                      weight_decay=self.cfg["weight_decay"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=self.cfg["epochs"])
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)

        best_loss, best_state, stale = float("inf"), None, 0
        self.history_ = []
        for epoch in range(self.cfg["epochs"]):
            self.net.train()
            total = torch.zeros((), device=device)
            for batch in loader:
                x_num, x_cat, offset, y = (t.to(device, non_blocking=True) for t in batch)
                optimiser.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=cuda):
                    outputs = self.net(x_num, x_cat, offset)
                loss = self._loss(y, outputs)
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                scaler.step(optimiser)
                scaler.update()
                total += loss.detach() * y.size(0)
            schedule.step()

            train_loss = float(total) / len(dataset)
            val_loss = train_loss
            if validation is not None:
                self.net.eval()
                with torch.no_grad():
                    val_loss = float(self._loss(validation[3], self.net(*validation[:3])))
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Deep model loss diverged at epoch {epoch}.")
            self.history_.append({"epoch": epoch, "train_nll": train_loss, "val_nll": val_loss})
            if val_loss < best_loss - 1e-5:
                best_loss, best_state, stale = val_loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.cfg["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.n_numeric_ = train.x_num.shape[1]
        return self

    @torch.no_grad()
    def predict_dist(self, data: FeatureSet) -> CountDistribution:
        if self.net is None:
            raise RuntimeError("Model is not fitted.")
        device = next(self.net.parameters()).device
        self.net.eval()
        x_num, x_cat, offset = (t.to(device) for t in self._tensors(data)[:3])
        mu, alpha, gate = self.net(x_num, x_cat, offset)
        mu_np, alpha_np = mu.cpu().numpy(), alpha.cpu().numpy()
        if gate is None:
            return CountDistribution(mu_np, alpha_np)
        return CountDistribution(mu_np, alpha_np, pi=torch.sigmoid(gate).cpu().numpy(), kind="zinb")

    # Persist weights as CPU tensors so artifacts load on machines without a GPU.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        net = state.pop("net")
        state["weights"] = None if net is None else {k: v.cpu() for k, v in net.state_dict().items()}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        weights = state.pop("weights")
        self.__dict__.update(state)
        self.net = None
        if weights is not None:
            self.net = self._build(self.n_numeric_)
            self.net.load_state_dict(weights)
            self.net.to(get_device()).eval()
