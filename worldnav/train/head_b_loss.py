"""Differentiable, metric-aware losses for Head B (no heavy imports at top)."""

from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU-only machine
    torch = None
    F = None
    _HAS_TORCH = False


def metric_aware_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    step_weight: float = 1.0,
    length_weight: float = 0.5,
    heading_weight: float = 0.5,
    over_multiplier: float = 2.5,
) -> dict:
    """Extra terms mirroring the official score.

    pred, gt: (B, Q, 3) normalized poses after the origin; valid: (B, Q).
    - step: SmoothL1 on consecutive pose deltas (RPE / curve shape).
    - length: asymmetric route-length error; over-length is weighted more,
      because FullRouteFidelity multiplies by min(1, L_ref / L_pred).
    - heading: 1 - cos(yaw error), the smooth proxy for heading fidelity.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    batch = pred.shape[0]
    origin = pred.new_zeros((batch, 1, 3))
    pred_path = torch.cat([origin, pred], dim=1)
    gt_path = torch.cat([origin, gt], dim=1)
    pred_delta = pred_path[:, 1:] - pred_path[:, :-1]
    gt_delta = gt_path[:, 1:] - gt_path[:, :-1]
    count = valid.sum().clamp(min=1.0)

    step = F.smooth_l1_loss(pred_delta, gt_delta, reduction="none").mean(-1)
    step_loss = (step * valid).sum() / count

    pred_len = (
        torch.sqrt((pred_delta[..., :2] ** 2).sum(-1) + 1e-8) * valid
    ).sum(1)
    gt_len = (
        torch.sqrt((gt_delta[..., :2] ** 2).sum(-1) + 1e-8) * valid
    ).sum(1)
    denom = gt_len.clamp(min=1.0)
    over = F.relu(pred_len - gt_len) / denom
    under = F.relu(gt_len - pred_len) / denom
    length_loss = (over_multiplier * over + under).mean()

    heading = (1.0 - torch.cos(pred[..., 2] - gt[..., 2])) * valid
    heading_loss = heading.sum() / count

    total = (
        step_weight * step_loss
        + length_weight * length_loss
        + heading_weight * heading_loss
    )
    return {
        "total": total,
        "step": step_loss.detach(),
        "length": length_loss.detach(),
        "heading": heading_loss.detach(),
    }


def action_frame_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    endpoint_weight: float = 1.0,
) -> dict:
    """Local action consistency and endpoint loss.

    The predicted path is rotated into the frame of its previous pose so that
    each step is compared as an action (forward, lateral, yaw).  The final
    valid pose is also supervised directly to anchor the route endpoint.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    batch = pred.shape[0]
    origin = pred.new_zeros((batch, 1, 3))
    pred_path = torch.cat([origin, pred], dim=1)
    gt_path = torch.cat([origin, gt], dim=1)
    pred_delta = pred_path[:, 1:] - pred_path[:, :-1]
    gt_delta = gt_path[:, 1:] - gt_path[:, :-1]

    def _to_action(delta: torch.Tensor, prev_yaw: torch.Tensor) -> torch.Tensor:
        cos_yaw = torch.cos(prev_yaw)
        sin_yaw = torch.sin(prev_yaw)
        dx = cos_yaw * delta[..., 0] + sin_yaw * delta[..., 1]
        dy = -sin_yaw * delta[..., 0] + cos_yaw * delta[..., 1]
        return torch.stack([dx, dy, delta[..., 2]], dim=-1)

    pred_action = _to_action(pred_delta, pred_path[:, :-1, 2])
    gt_action = _to_action(gt_delta, gt_path[:, :-1, 2])
    action = F.smooth_l1_loss(pred_action, gt_action, reduction="none").mean(-1)
    action_loss = (action * valid).sum() / valid.sum().clamp(min=1.0)

    lengths = valid.sum(1).long()
    endpoint_valid = (lengths > 0).float()
    last_index = (lengths - 1).clamp(min=0)
    row_index = torch.arange(batch, device=pred.device)
    endpoint = F.smooth_l1_loss(
        pred[row_index, last_index, :2],
        gt[row_index, last_index, :2],
        reduction="none",
    ).mean(-1)
    endpoint_loss = (
        endpoint * endpoint_valid
    ).sum() / endpoint_valid.sum().clamp(min=1.0)

    total = action_loss + endpoint_weight * endpoint_loss
    return {
        "total": total,
        "action": action_loss.detach(),
        "endpoint": endpoint_loss.detach(),
    }


def frf_proxy_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    beta: float = 4.0,
) -> dict:
    """Differentiable proxy for Full-Route Fidelity (span-normalized max error).

    Approximates ``max_t ||p_t - g_t||_2 / span(g)`` with a smooth LogSumExp
    over valid steps so worst-case trajectory kinks are penalized directly.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    dists = torch.sqrt(((pred[..., :2] - gt[..., :2]) ** 2).sum(-1) + 1e-8)
    gt_radii = torch.sqrt((gt[..., :2] ** 2).sum(-1) + 1e-8) * valid
    span = gt_radii.max(dim=1).values.clamp(min=1.0)

    has_valid = valid.sum(dim=1) > 0
    neg_inf = torch.full_like(dists, -1e4)
    masked_scaled = torch.where(valid > 0.5, beta * dists, neg_inf)
    soft_max_dist = torch.logsumexp(masked_scaled, dim=1) / float(beta)
    norm_err = soft_max_dist / span
    if has_valid.any():
        loss = norm_err[has_valid].mean()
    else:
        loss = pred.new_zeros(())
    return {
        "total": loss,
        "frf_proxy": loss.detach(),
    }


def _true_route_length(gt_poses: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Arc length (xy metres) of each ground-truth route ``(B,)``."""
    batch = gt_poses.shape[0]
    origin = gt_poses.new_zeros((batch, 1, 3))
    path = torch.cat([origin, gt_poses], dim=1)
    delta = path[:, 1:] - path[:, :-1]
    step_len = torch.sqrt((delta[..., :2] ** 2).sum(-1) + 1e-8)
    return (step_len * valid).sum(dim=1)


def world_model_loss(
    world_pred: torch.Tensor | None,
    target_feats: torch.Tensor | None,
    step_indices: torch.Tensor | None,
    future_valid: torch.Tensor | None,
    length_pred: torch.Tensor | None,
    gt_poses: torch.Tensor | None,
    valid: torch.Tensor | None,
    world_weight: float = 1.0,
    length_weight: float = 1.0,
) -> dict:
    """Phase K world-model losses.

    - ``world``: features predicted at ``step_indices`` are matched with the
      detached visual features of the corresponding future frames using
      ``0.5 * (1 - cosine) + 0.5 * smooth_l1``, masked by ``future_valid``.
    - ``route_len``: predicted total route length versus the true xy arc
      length of ``gt_poses``.

    ``world_pred`` is ``(B, Q, D)``, ``target_feats`` is ``(B, K, D)`` and
    ``step_indices`` is ``(B, K)``.  ``future_valid`` may be ``(B, K)`` or
    ``(B, Q)`` (it is gathered with ``step_indices`` in the latter case).
    """
    device = None
    for tensor in (
        world_pred,
        target_feats,
        length_pred,
        gt_poses,
        step_indices,
    ):
        if tensor is not None:
            device = tensor.device
            break
    if device is None:
        device = torch.device("cpu")
    world_loss = torch.zeros((), device=device)
    route_loss = torch.zeros((), device=device)

    if (
        world_pred is not None
        and target_feats is not None
        and step_indices is not None
    ):
        pred = world_pred.float()
        target = target_feats.float()
        step_indices = step_indices.long()
        gather_idx = step_indices.unsqueeze(-1).expand(
            -1, -1, pred.shape[-1]
        )
        selected = torch.gather(pred, dim=1, index=gather_idx)
        if target.dim() == 2:
            target = target.unsqueeze(0).expand(selected.shape[0], -1, -1)
        if target.shape[1] != selected.shape[1]:
            target = target[:, : selected.shape[1]]
        cosine = F.cosine_similarity(selected, target, dim=-1)
        smooth = F.smooth_l1_loss(
            selected, target, reduction="none"
        ).mean(dim=-1)
        per_step = 0.5 * (1.0 - cosine) + 0.5 * smooth

        if future_valid is None:
            mask = torch.ones_like(per_step)
        else:
            mask = future_valid.float()
            if mask.shape != per_step.shape and mask.dim() == 2:
                if mask.shape[1] == pred.shape[1]:
                    mask = torch.gather(mask, dim=1, index=step_indices)
                else:
                    mask = mask[:, : per_step.shape[1]]
        world_loss = (per_step * mask).sum() / mask.sum().clamp(min=1.0)

    if length_pred is not None and gt_poses is not None:
        gt_poses = gt_poses.float()
        length_pred = length_pred.float().reshape(-1)
        if valid is None:
            valid = torch.ones(
                gt_poses.shape[:2],
                device=gt_poses.device,
                dtype=gt_poses.dtype,
            )
        valid = valid.float()
        true_length = _true_route_length(gt_poses, valid)
        row_mask = (valid.sum(dim=1) > 0).float()
        route = F.smooth_l1_loss(
            length_pred, true_length, reduction="none"
        )
        route_loss = (route * row_mask).sum() / row_mask.sum().clamp(min=1.0)

    total = world_weight * world_loss + length_weight * route_loss
    return {
        "total": total,
        "world": world_loss.detach(),
        "route_len": route_loss.detach(),
    }


def flow_matching_loss(
    flow_refiner,
    cond: torch.Tensor,
    tau_base: torch.Tensor,
    gt_poses: torch.Tensor,
    valid: torch.Tensor | None,
    loss_type: str = "smooth_l1",
) -> dict:
    """Conditional flow-matching loss for the residual pose refiner.

    ``target_delta = gt_poses - tau_base.detach()``.  A random timestep and
    Gaussian noise define the linear path ``x_t = (1 - t) * z0 + t * delta``
    with target velocity ``delta - z0``.  The refiner is supervised only on
    valid steps.
    """
    dtype = cond.dtype
    target_delta = gt_poses.to(dtype=dtype) - tau_base.detach().to(dtype=dtype)
    batch = target_delta.shape[0]
    t = torch.rand(batch, device=target_delta.device, dtype=dtype)
    z0 = torch.randn_like(target_delta)
    t_b = t.view(batch, 1, 1)
    x_t = (1.0 - t_b) * z0 + t_b * target_delta
    v_target = target_delta - z0
    v_pred = flow_refiner(x_t, t, cond)

    if loss_type == "mse":
        per_step = F.mse_loss(v_pred, v_target, reduction="none").mean(dim=-1)
    else:
        per_step = F.smooth_l1_loss(
            v_pred, v_target, reduction="none"
        ).mean(dim=-1)
    per_step = per_step.float()
    if valid is None:
        mask = torch.ones_like(per_step)
    else:
        mask = valid.float()
    flow_loss = (per_step * mask).sum() / mask.sum().clamp(min=1.0)
    return {
        "total": flow_loss,
        "flow": flow_loss.detach(),
    }
