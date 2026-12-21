"""
Improved Elastic Weight Consolidation (IEWC) from
"Improved Elastic Weight Consolidation as an Optimization Constraint for Continual Learning"
Paper: https://arxiv.org/abs/2611.16039
Code: https://github.com/Axym-Labs/iewc

IEWC keeps the EWC penalty, the server-side averaging and the online accumulation of `ewc`
and only changes the diagonal importance that each client computes at the end of a task.
Each sample contributes its squared parameter gradient divided by its own squared
output-gradient norm, so well-fitted samples are not down-weighted by their small loss gradient:

    F_client = sum_n h_n * g_n^2 / (s_n + tau)

where `g_n` is the per-sample gradient of the loss w.r.t. the parameters, `s_n = ||dl_n / df_n||^2`
(see `IEWC.output_scale`), `tau = kappa * median{s_n : s_n > 0}` over the client's samples, and the
weights `h_n` are 1 (`uniform`), residual-diversity weights (`rdw`), or given by a custom function
(see `IEWC.get_sample_weighting`). The weights are normalized to mean 1 on each client, so the
server's division by the total number of samples gives a sample-weighted average over clients.

The importance has a different scale than in `ewc`, so `ewc_lambda` has to be tuned separately.
Unlike `ewc`, samples are not weighted by p(y|x) and the importance is computed in eval mode.
"""

from typing import Callable, List, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from _models import register_model
from _models.ewc import EWC
from utils.tools import str_to_bool


def squared_norm(output_grads: torch.Tensor) -> torch.Tensor:
    """Default output geometry (identity metric): `s_n = ||r_n||^2` for each row `r_n`."""
    return output_grads.flatten(1).pow(2).sum(1)


class ResidualBasis:
    """
    Streaming residual-diversity weights (RDW).

    Keeps an orthonormal basis of at most `max_size` earlier gradient directions (on CPU)
    and returns, for each new gradient, the squared norm of its unit direction outside that span.
    """

    def __init__(self, dim: int, max_size: int = 64, eps: float = 1e-12):
        self.basis = torch.zeros(max_size, dim)
        self.size = 0
        self.eps = eps

    def weight(self, grad: torch.Tensor) -> float:
        norm = grad.norm()
        if norm == 0:
            return 0.0
        residual = (grad / norm).detach().float().cpu()
        if self.size > 0:
            basis = self.basis[: self.size]
            residual = residual - basis.t() @ (basis @ residual)
        h = residual.pow(2).sum().item()
        if h > self.eps and self.size < len(self.basis):
            self.basis[self.size] = residual / h**0.5
            self.size += 1
        return h


def iewc_importance(
    net: nn.Module,
    forward: Callable[[torch.Tensor], torch.Tensor],
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    kappa: float = 1e-2,
    sample_weighting: Union[str, Callable] = "uniform",
    rdw_max_basis: int = 64,
    output_scale: Callable[[torch.Tensor], torch.Tensor] = squared_norm,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the (unnormalized) diagonal IEWC importance of one client.

    Args:
        net: the network (with `get_params` / `get_grads`)
        forward: maps inputs to the logits the loss is computed on
        batches: a list of `(inputs, labels)` batches, already on the device; both passes use them
        kappa: relative damping, `tau = kappa * median{s_n : s_n > 0}`
        sample_weighting: `uniform`, `rdw`, or a function `fn(x, y, flat_grad) -> float` called once per
            sample in order, returning a non-negative (unnormalized) weight
        rdw_max_basis: maximum number of directions kept by RDW
        output_scale: maps the output gradients `(B, ...)` to the scales `s_n` `(B,)`

    Returns:
        `sum_n h_n * g_n^2 / (s_n + tau)` with the weights `h_n` normalized to mean 1 (same shape as
        `net.get_params()`), and the normalized weights
    """
    if not callable(sample_weighting) and sample_weighting not in ("uniform", "rdw"):
        raise ValueError(f"Unknown sample weighting: {sample_weighting}")

    if not batches:  # a client without samples for this task contributes no importance
        return torch.zeros_like(net.get_params()), torch.ones(0)

    was_training = net.training
    net.eval()

    # pass 1: output gradients only, to get the scales s_n and the damping tau
    scales = []
    for inputs, labels in batches:
        with torch.no_grad():
            outputs = forward(inputs).float()
        outputs.requires_grad_(True)
        loss = F.cross_entropy(outputs, labels, reduction="sum")
        output_grads = torch.autograd.grad(loss, outputs)[0]
        scales.append(output_scale(output_grads).detach().float().cpu())
    scales = torch.cat(scales)
    positive = scales[scales > 0]
    tau = kappa * positive.quantile(0.5).item() if len(positive) > 0 else 0.0

    # pass 2: per-sample parameter gradients
    fish = torch.zeros_like(net.get_params())
    basis = ResidualBasis(fish.numel(), rdw_max_basis) if sample_weighting == "rdw" else None
    weights = torch.ones(len(scales))
    n = 0
    for inputs, labels in batches:
        for ex, lab in zip(inputs, labels):
            net.zero_grad()
            loss = F.cross_entropy(forward(ex.unsqueeze(0)).float(), lab.unsqueeze(0))
            loss.backward()
            grads = net.get_grads()
            if basis is not None:
                weights[n] = basis.weight(grads)
            elif callable(sample_weighting):
                weights[n] = float(sample_weighting(ex, lab, grads))
                if weights[n] < 0:
                    raise ValueError("Sample weights must be non-negative")
            denom = scales[n].item() + tau
            if denom > 0:
                fish += weights[n].item() * grads**2 / denom
            n += 1

    if weights.sum() > 0:
        fish *= n / weights.sum().item()
        weights *= n / weights.sum()
    else:  # all weights are zero: the importance is zero
        weights.fill_(1.0)
    net.zero_grad(set_to_none=True)
    net.train(was_training)
    return fish, weights


@register_model("iewc")
class IEWC(EWC):
    """Federated continual learning with Improved Elastic Weight Consolidation (IEWC)."""

    def __init__(
        self,
        fabric,
        network: nn.Module,
        device: str,
        num_comm_rounds: int,
        optimizer: str = "AdamW",
        lr: float = 3e-4,
        wd_reg: float = 0,
        avg_type: str = "weighted",
        linear_probe: str_to_bool = False,
        slca: str_to_bool = False,
        ewc_lambda: float = 1,
        ewc_gamma: float = 0.9,
        kappa: float = 1e-2,
        sample_weighting: str = "uniform",
        rdw_max_basis: int = 64,
    ) -> None:
        super().__init__(
            fabric,
            network,
            device,
            num_comm_rounds,
            optimizer,
            lr,
            wd_reg,
            avg_type,
            linear_probe,
            slca,
            ewc_lambda,
            ewc_gamma,
        )
        # kappa: relative damping, tau = kappa * median of the nonzero output-gradient scales of the task
        # sample_weighting: `uniform` or residual-diversity weighting (`rdw`); `rdw` stores
        #   rdw_max_basis x num_params floats on CPU, which is large for ViTs
        if sample_weighting not in ("uniform", "rdw"):
            raise ValueError(f"Unknown sample weighting: {sample_weighting}")
        self.kappa = kappa
        self.sample_weighting = sample_weighting
        self.rdw_max_basis = rdw_max_basis

    def output_scale(self, output_grads: torch.Tensor) -> torch.Tensor:
        """
        Maps the output gradients `r_n` (one per row) to the scales `s_n = r_n^T G_n^{-1} r_n`.
        The default is the identity metric. Override this method to use a different output geometry.
        """
        return squared_norm(output_grads)

    def get_sample_weighting(self):
        """
        Returns the aggregation weights used by `iewc_importance`: `uniform` or `rdw` (from `--sample_weighting`).
        Override this method to return a function `fn(x, y, flat_grad) -> float` with custom non-negative weights.
        """
        return self.sample_weighting

    def end_task_client(self, train_loader, server_info):
        net = self.network.module
        batches = []
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device).long()
            batches.append((self.test_transform(inputs), labels % self.cpt))

        def forward(x):
            return net(x)[:, self.cur_offset : self.cur_offset + self.cpt]

        fish, _ = iewc_importance(
            net,
            forward,
            batches,
            kappa=self.kappa,
            sample_weighting=self.get_sample_weighting(),
            rdw_max_basis=self.rdw_max_basis,
            output_scale=self.output_scale,
        )
        self.fish = fish.cpu()
        return self.get_client_info(train_loader)
