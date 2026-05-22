#!/usr/bin/env python3
"""
GPU-accelerated hierarchical compact-support RBF solver for LV deformation.

The solver keeps the repository's existing input/output convention:
  - undeformed STL and deformed STL are used as surface displacement data
  - LV_merged_ansys_data_100k_nodes.csv is used for optional validation
  - CSV/VTP point-cloud outputs are written for ParaView-compatible inspection

The internal model trains in normalized coordinates, then writes all predicted
coordinates and displacements back in millimeters.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import trimesh
from sklearn.neighbors import NearestNeighbors

from vtp_utils import save_csv_and_vtp


DTYPE = torch.float32
CENTER_TYPE_NAMES = ("coarse", "surface", "boundary", "adaptive")
CENTER_TYPE_ID = {name: i for i, name in enumerate(CENTER_TYPE_NAMES)}


@dataclass
class Normalization:
    center_mm: List[float]
    scale_mm: float

    @classmethod
    def from_points(cls, points_mm: np.ndarray) -> "Normalization":
        lo = points_mm.min(axis=0)
        hi = points_mm.max(axis=0)
        center = 0.5 * (lo + hi)
        scale = float(np.max(hi - lo))
        if scale <= 0:
            raise ValueError("Cannot normalize degenerate point cloud")
        return cls(center_mm=center.astype(float).tolist(), scale_mm=scale)

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.center_mm, dtype=np.float32)

    def normalize_points(self, points_mm: np.ndarray) -> np.ndarray:
        return ((points_mm - self.center) / self.scale_mm).astype(np.float32)

    def denormalize_points(self, points_norm: np.ndarray) -> np.ndarray:
        return (points_norm * self.scale_mm + self.center).astype(np.float64)

    def normalize_displacements(self, disp_mm: np.ndarray) -> np.ndarray:
        return (disp_mm / self.scale_mm).astype(np.float32)

    def denormalize_displacements(self, disp_norm: np.ndarray) -> np.ndarray:
        return (disp_norm * self.scale_mm).astype(np.float64)


@dataclass
class SolverConfig:
    base_dir: str
    ref: str
    defo: str
    gt_csv: str
    out: str
    device: str = "cuda"
    seed: int = 234
    coarse_centers: int = 1800
    surface_centers: int = 2600
    boundary_centers: int = 1400
    adaptive_centers: int = 2400
    interior_points: int = 20000
    volume_eval_points: int = 8000
    topk: int = 96
    prefit_iters: int = 1200
    fit_iters: int = 3500
    lbfgs_iters: int = 60
    surface_batch: int = 8192
    interior_batch: int = 4096
    eval_batch: int = 16384
    lr: float = 2.0e-3
    lr_final: float = 2.0e-4
    lbfgs_lr: float = 0.6
    adamw_weight_decay: float = 1.0e-6
    support_multiplier_coarse: float = 3.5
    support_multiplier_surface: float = 2.0
    support_multiplier_boundary: float = 1.35
    support_multiplier_adaptive: float = 1.25
    min_support_radius: float = 0.018
    boundary_band_frac: float = 0.08
    base_tol_mm: float = 0.5
    hard_base: bool = True
    base_blend_frac: float = 0.035
    boundary_data_weight: float = 8.0
    base_data_weight: float = 60.0
    soft_base_weight: float = 80.0
    incomp_weight: float = 2.0e-2
    neo_weight: float = 2.0e-3
    smooth_weight: float = 1.0e-3
    weight_reg: float = 3.0e-6
    jacobian_floor: float = 0.08
    kappa_ratio: float = 20.0
    eval_interval: int = 100
    lbfgs_surface_points: int = 16000
    lbfgs_interior_points: int = 4096
    skip_adaptive: bool = False
    skip_physics: bool = False
    skip_lbfgs: bool = False
    green_strain: bool = True
    volume_weight: float = 0.0
    volume_batch: int = 65536


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_torch(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(array, dtype=DTYPE, device=device)


def load_mesh_pair(ref_path: str, defo_path: str) -> Tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray, np.ndarray]:
    mesh_ref = trimesh.load(ref_path, force="mesh")
    mesh_def = trimesh.load(defo_path, force="mesh")
    if len(mesh_ref.vertices) != len(mesh_def.vertices):
        raise ValueError(
            f"Reference/deformed vertex count mismatch: {len(mesh_ref.vertices)} vs {len(mesh_def.vertices)}"
        )

    v_ref = np.asarray(mesh_ref.vertices, dtype=np.float64)
    v_def = np.asarray(mesh_def.vertices, dtype=np.float64)

    # Repository STLs are in meters. The output pipeline has historically used mm.
    if np.nanmax(np.abs(v_ref)) < 10.0:
        v_ref = v_ref * 1000.0
        v_def = v_def * 1000.0
        mesh_ref.vertices = v_ref
        mesh_def.vertices = v_def

    return mesh_ref, mesh_def, v_ref, v_def



def fps_numpy(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """
    GPU-accelerated farthest-point sampling.

    This keeps the original FPS idea, but moves the distance update to CUDA.
    It is much faster on A100 and preserves the center quality better than
    pure random sampling.
    """
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]

    if count <= 0 or n == 0:
        return np.empty((0,), dtype=np.int64)
    if count >= n:
        return np.arange(n, dtype=np.int64)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        pts = torch.as_tensor(points, dtype=DTYPE, device=device)

        selected = torch.empty(count, dtype=torch.long, device=device)
        first = int(rng.integers(0, n))
        selected[0] = first

        diff = pts - pts[first:first + 1]
        min_d2 = torch.sum(diff * diff, dim=1)

        report_every = max(500, count // 10)

        for i in range(1, count):
            idx = torch.argmax(min_d2)
            selected[i] = idx

            diff = pts - pts[idx:idx + 1]
            d2 = torch.sum(diff * diff, dim=1)
            min_d2 = torch.minimum(min_d2, d2)

            if i % report_every == 0 or i == count - 1:
                print(f"[info] GPU FPS progress: {i + 1}/{count}", flush=True)

        return selected.detach().cpu().numpy().astype(np.int64)

    # CPU fallback
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(rng.integers(0, n))
    d2 = np.sum((points - points[selected[0]]) ** 2, axis=1)
    for i in range(1, count):
        idx = int(np.argmax(d2))
        selected[i] = idx
        d2 = np.minimum(d2, np.sum((points - points[idx]) ** 2, axis=1))
    return selected


def random_choice_points(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) == 0 or count <= 0:
        return np.empty((0, 3), dtype=np.float32)
    if count >= len(points):
        return points.astype(np.float32)
    idx = rng.choice(len(points), size=count, replace=False)
    return points[idx].astype(np.float32)


def sample_volume_points(
    mesh: trimesh.Trimesh,
    count: int,
    rng: np.random.Generator,
    fallback_surface: Optional[np.ndarray] = None,
    max_rounds: int = 40,
) -> np.ndarray:
    """Try true interior rejection sampling, then fall back to center-to-surface chords."""
    if count <= 0:
        return np.empty((0, 3), dtype=np.float32)

    lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
    accepted: List[np.ndarray] = []
    needed = count

    for _ in range(max_rounds):
        if needed <= 0:
            break
        candidates = rng.uniform(lo, hi, size=(max(needed * 3, 4096), 3))
        try:
            mask = mesh.contains(candidates)
        except Exception:
            mask = None
        if mask is None:
            break
        inside = candidates[mask]
        if len(inside) > 0:
            accepted.append(inside[:needed])
            needed -= min(needed, len(inside))

    if accepted and sum(len(x) for x in accepted) >= max(32, int(0.2 * count)):
        pts = np.concatenate(accepted, axis=0)[:count]
        return pts.astype(np.float32)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if fallback_surface is None:
        fallback_surface = vertices
    centroid = vertices.mean(axis=0)
    surface = random_choice_points(fallback_surface, count, rng).astype(np.float64)
    if len(surface) < count:
        extra = random_choice_points(vertices, count - len(surface), rng).astype(np.float64)
        surface = np.concatenate([surface, extra], axis=0)

    t = rng.uniform(0.08, 0.92, size=(count, 1))
    chord_points = centroid[None, :] + t * (surface[:count] - centroid[None, :])
    return chord_points.astype(np.float32)


def auto_support_radius(
    centers: np.ndarray,
    multiplier: float,
    min_radius: float,
    neighbors: int = 8,
) -> np.ndarray:
    if len(centers) == 0:
        return np.empty((0,), dtype=np.float32)
    if len(centers) == 1:
        return np.asarray([max(min_radius, multiplier * min_radius)], dtype=np.float32)

    k = min(neighbors + 1, len(centers))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nn.fit(centers)
    distances, _ = nn.kneighbors(centers)
    local = distances[:, 1:].mean(axis=1)
    radius = np.maximum(local * multiplier, min_radius)
    return radius.astype(np.float32)


def fit_affine_initialization(x_norm: np.ndarray, u_norm: np.ndarray, max_points: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x_norm)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        x_fit = x_norm[idx]
        u_fit = u_norm[idx]
    else:
        x_fit = x_norm
        u_fit = u_norm
    design = np.concatenate([np.ones((len(x_fit), 1), dtype=np.float32), x_fit.astype(np.float32)], axis=1)
    coeff, *_ = np.linalg.lstsq(design, u_fit.astype(np.float32), rcond=1.0e-6)
    bias = coeff[0].astype(np.float32)
    affine = coeff[1:].T.astype(np.float32)
    return affine, bias


class CompactRBFModel(nn.Module):
    def __init__(
        self,
        centers: np.ndarray,
        radii: np.ndarray,
        center_types: np.ndarray,
        topk: int,
        hard_base: bool,
        base_axis: int,
        base_value: float,
        base_blend: float,
        affine_init: Optional[np.ndarray] = None,
        bias_init: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.register_buffer("centers", torch.as_tensor(centers, dtype=DTYPE))
        self.register_buffer("radii", torch.as_tensor(radii, dtype=DTYPE).clamp_min(1.0e-6))
        self.register_buffer("center_types", torch.as_tensor(center_types, dtype=torch.long))
        self.topk = int(topk)
        self.hard_base = bool(hard_base)
        self.base_axis = int(base_axis)
        self.base_value = float(base_value)
        self.base_blend = max(float(base_blend), 1.0e-5)

        self.weights = nn.Parameter(torch.zeros((len(centers), 3), dtype=DTYPE))
        self.affine = nn.Parameter(torch.zeros((3, 3), dtype=DTYPE))
        self.bias = nn.Parameter(torch.zeros(3, dtype=DTYPE))
        if affine_init is not None:
            self.affine.data.copy_(torch.as_tensor(affine_init, dtype=DTYPE))
        if bias_init is not None:
            self.bias.data.copy_(torch.as_tensor(bias_init, dtype=DTYPE))

    def _local_basis(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = min(self.topk, self.centers.shape[0])
        distances = torch.cdist(x, self.centers)
        local_dist, local_idx = torch.topk(distances, k=k, dim=1, largest=False)
        local_radii = self.radii[local_idx].clamp_min(1.0e-6)
        q = local_dist / local_radii
        omq = (1.0 - q).clamp_min(0.0)
        phi = omq.pow(4) * (4.0 * q + 1.0)
        phi = torch.where(q < 1.0, phi, torch.zeros_like(phi))
        return phi, local_idx, q

    def _gate(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.hard_base:
            return torch.ones(x.shape[0], dtype=x.dtype, device=x.device), torch.zeros_like(x)
        t = (self.base_value - x[:, self.base_axis]) / self.base_blend
        t_clamped = t.clamp(0.0, 1.0)
        gate = t_clamped * t_clamped * (3.0 - 2.0 * t_clamped)
        active = (t > 0.0) & (t < 1.0)
        grad = torch.zeros_like(x)
        dgate_dt = 6.0 * t_clamped * (1.0 - t_clamped)
        grad[:, self.base_axis] = torch.where(
            active,
            -dgate_dt / self.base_blend,
            torch.zeros_like(dgate_dt),
        )
        return gate, grad

    def forward_with_grad(self, x: torch.Tensor, need_grad: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        phi, local_idx, q = self._local_basis(x)
        local_weights = self.weights[local_idx]
        rbf = torch.sum(phi[:, :, None] * local_weights, dim=1)
        raw_u = x @ self.affine.T + self.bias[None, :] + rbf

        raw_grad = None
        if need_grad:
            local_centers = self.centers[local_idx]
            local_radii = self.radii[local_idx].clamp_min(1.0e-6)
            diff = x[:, None, :] - local_centers
            omq = (1.0 - q).clamp_min(0.0)
            grad_phi = -20.0 * omq.pow(3)[:, :, None] * diff / (local_radii[:, :, None] ** 2)
            grad_phi = torch.where((q < 1.0)[:, :, None], grad_phi, torch.zeros_like(grad_phi))
            raw_grad = self.affine[None, :, :] + torch.einsum("bko,bki->boi", local_weights, grad_phi)

        gate, gate_grad = self._gate(x)
        u = gate[:, None] * raw_u
        if not need_grad:
            return u, None

        grad = gate[:, None, None] * raw_grad + raw_u[:, :, None] * gate_grad[:, None, :]
        return u, grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.forward_with_grad(x, need_grad=False)
        return u

    def regularization_loss(self) -> torch.Tensor:
        scaled = self.weights / self.radii[:, None].clamp_min(1.0e-6)
        return scaled.pow(2).mean() + 0.01 * self.affine.pow(2).mean()


def make_base_and_boundary_masks(x_norm: np.ndarray, z_max_norm: float, base_tol_norm: float, boundary_band_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    z = x_norm[:, 2]
    base_mask = np.abs(z - z_max_norm) <= base_tol_norm
    boundary_mask = (z_max_norm - z) <= boundary_band_frac
    return base_mask, boundary_mask


def make_surface_weights(base_mask: np.ndarray, boundary_mask: np.ndarray, cfg: SolverConfig) -> np.ndarray:
    weights = np.ones(len(base_mask), dtype=np.float32)
    weights[boundary_mask] *= float(cfg.boundary_data_weight)
    weights[base_mask] *= float(cfg.base_data_weight)
    return weights


def build_initial_centers(
    mesh_ref: trimesh.Trimesh,
    x_norm: np.ndarray,
    base_mask: np.ndarray,
    boundary_mask: np.ndarray,
    cfg: SolverConfig,
    rng: np.random.Generator,
    norm: Normalization,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    print("[info] Building hierarchical RBF centers", flush=True)

    surface_idx = fps_numpy(x_norm, cfg.surface_centers, rng)
    c_surface = x_norm[surface_idx]

    boundary_candidates = x_norm[boundary_mask | base_mask]
    if len(boundary_candidates) == 0:
        boundary_candidates = x_norm[base_mask] if base_mask.any() else x_norm
    boundary_idx = fps_numpy(boundary_candidates, cfg.boundary_centers, rng)
    c_boundary = boundary_candidates[boundary_idx]

    coarse_count_pool = max(cfg.coarse_centers * 4, cfg.coarse_centers + 512)

    volume_pool_mm = sample_gt_points_mm(cfg.gt_csv, coarse_count_pool, rng)
    if volume_pool_mm is not None:
        print(f"[info] Using GT CSV nodes for coarse volume center pool: {len(volume_pool_mm)} points", flush=True)
    else:
        print("[warn] GT CSV node sampling unavailable; falling back to mesh volume sampling", flush=True)
        volume_pool_mm = sample_volume_points(mesh_ref, coarse_count_pool, rng, fallback_surface=norm.denormalize_points(x_norm))

    volume_pool_norm = norm.normalize_points(volume_pool_mm)
    coarse_idx = fps_numpy(volume_pool_norm, cfg.coarse_centers, rng)
    c_coarse = volume_pool_norm[coarse_idx]

    centers = np.concatenate([c_coarse, c_surface, c_boundary], axis=0).astype(np.float32)
    types = np.concatenate([
        np.full(len(c_coarse), CENTER_TYPE_ID["coarse"], dtype=np.int64),
        np.full(len(c_surface), CENTER_TYPE_ID["surface"], dtype=np.int64),
        np.full(len(c_boundary), CENTER_TYPE_ID["boundary"], dtype=np.int64),
    ])
    radii = np.concatenate([
        auto_support_radius(c_coarse, cfg.support_multiplier_coarse, cfg.min_support_radius),
        auto_support_radius(c_surface, cfg.support_multiplier_surface, cfg.min_support_radius),
        auto_support_radius(c_boundary, cfg.support_multiplier_boundary, cfg.min_support_radius * 0.6),
    ]).astype(np.float32)

    print(
        f"[info] Initial centers: coarse={len(c_coarse)}, surface={len(c_surface)}, boundary={len(c_boundary)}",
        flush=True,
    )
    return centers, radii, types


def append_adaptive_centers(
    centers: np.ndarray,
    radii: np.ndarray,
    types: np.ndarray,
    x_norm: np.ndarray,
    residual_norm: np.ndarray,
    cfg: SolverConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cfg.skip_adaptive or cfg.adaptive_centers <= 0:
        return centers, radii, types

    pool_size = min(len(x_norm), max(cfg.adaptive_centers * 8, cfg.adaptive_centers))
    pool_idx = np.argpartition(-residual_norm, pool_size - 1)[:pool_size]
    pool = x_norm[pool_idx]
    selected_local = fps_numpy(pool, cfg.adaptive_centers, rng)
    c_adapt = pool[selected_local]
    r_adapt = auto_support_radius(c_adapt, cfg.support_multiplier_adaptive, cfg.min_support_radius * 0.5)
    t_adapt = np.full(len(c_adapt), CENTER_TYPE_ID["adaptive"], dtype=np.int64)

    centers2 = np.concatenate([centers, c_adapt], axis=0).astype(np.float32)
    radii2 = np.concatenate([radii, r_adapt], axis=0).astype(np.float32)
    types2 = np.concatenate([types, t_adapt], axis=0)
    print(f"[info] Added adaptive centers: {len(c_adapt)} from highest surface residuals", flush=True)
    return centers2, radii2, types2


def random_batch(x: torch.Tensor, count: int) -> torch.Tensor:
    if len(x) <= count:
        return torch.arange(len(x), device=x.device)
    return torch.randint(0, len(x), (count,), device=x.device)


def deformation_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    err2 = (pred - target).pow(2).sum(dim=1)
    return (weights * err2).sum() / weights.sum().clamp_min(1.0)


def physics_losses(
    model: CompactRBFModel,
    x_int: torch.Tensor,
    cfg: SolverConfig,
) -> Dict[str, torch.Tensor]:
    if cfg.skip_physics or len(x_int) == 0:
        zero = torch.zeros((), dtype=DTYPE, device=next(model.parameters()).device)
        return {"incomp": zero, "neo": zero, "smooth": zero, "jac_inv": zero}

    _, grad = model.forward_with_grad(x_int, need_grad=True)
    eye = torch.eye(3, dtype=DTYPE, device=x_int.device)[None, :, :]
    f = eye + grad
    j = torch.det(f)
    c = torch.einsum("nki,nkj->nij", f, f)
    i1 = torch.einsum("nii->n", c)

    incomp = (j - 1.0).pow(2).mean()
    j_safe = j.clamp_min(cfg.jacobian_floor).clamp_max(20.0)
    log_j = torch.log(j_safe)
    inversion = torch.relu(cfg.jacobian_floor - j).pow(2).mean()
    neo = (0.5 * (i1 - 3.0) - log_j + 0.5 * cfg.kappa_ratio * log_j.pow(2)).mean() + 50.0 * inversion
    smooth = grad.pow(2).mean()
    return {"incomp": incomp, "neo": neo, "smooth": smooth, "jac_inv": inversion}


def total_loss(
    model: CompactRBFModel,
    x_surface: torch.Tensor,
    u_surface: torch.Tensor,
    weights_surface: torch.Tensor,
    x_base: torch.Tensor,
    x_interior: torch.Tensor,
    cfg: SolverConfig,
    include_physics: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred_surface = model(x_surface)
    data = deformation_loss(pred_surface, u_surface, weights_surface)

    if len(x_base) > 0:
        base_pred = model(x_base)
        base = base_pred.pow(2).sum(dim=1).mean()
    else:
        base = torch.zeros((), dtype=DTYPE, device=x_surface.device)

    if include_physics:
        phys = physics_losses(model, x_interior, cfg)
    else:
        zero = torch.zeros((), dtype=DTYPE, device=x_surface.device)
        phys = {"incomp": zero, "neo": zero, "smooth": zero, "jac_inv": zero}

    reg = model.regularization_loss()
    loss = (
        data
        + cfg.soft_base_weight * base
        + cfg.incomp_weight * phys["incomp"]
        + cfg.neo_weight * phys["neo"]
        + cfg.smooth_weight * phys["smooth"]
        + cfg.weight_reg * reg
    )
    parts = {
        "loss": float(loss.detach().cpu()),
        "data": float(data.detach().cpu()),
        "base": float(base.detach().cpu()),
        "incomp": float(phys["incomp"].detach().cpu()),
        "neo": float(phys["neo"].detach().cpu()),
        "smooth": float(phys["smooth"].detach().cpu()),
        "reg": float(reg.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def predict_displacement_norm(
    model: CompactRBFModel,
    x: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(x), batch_size):
        chunks.append(model(x[start:start + batch_size]).detach())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_surface_metrics(
    model: CompactRBFModel,
    x_surface: torch.Tensor,
    u_surface: torch.Tensor,
    base_mask: np.ndarray,
    boundary_mask: np.ndarray,
    norm: Normalization,
    batch_size: int,
) -> Dict[str, float]:
    pred = predict_displacement_norm(model, x_surface, batch_size)
    err_mm = torch.linalg.norm(pred - u_surface, dim=1).detach().cpu().numpy() * norm.scale_mm

    def masked_stats(mask: np.ndarray, prefix: str) -> Dict[str, float]:
        if mask.any():
            e = err_mm[mask]
            return {
                f"{prefix}_mae_mm": float(np.mean(e)),
                f"{prefix}_rmse_mm": float(np.sqrt(np.mean(e * e))),
                f"{prefix}_p95_mm": float(np.percentile(e, 95.0)),
                f"{prefix}_max_mm": float(np.max(e)),
            }
        return {
            f"{prefix}_mae_mm": float("nan"),
            f"{prefix}_rmse_mm": float("nan"),
            f"{prefix}_p95_mm": float("nan"),
            f"{prefix}_max_mm": float("nan"),
        }

    metrics = masked_stats(np.ones(len(err_mm), dtype=bool), "surface")
    metrics.update(masked_stats(base_mask, "base"))
    metrics.update(masked_stats(boundary_mask, "boundary_band"))
    metrics.update(masked_stats(~boundary_mask, "nonboundary"))
    score = metrics["surface_rmse_mm"]
    if not math.isnan(metrics["boundary_band_rmse_mm"]):
        score += 0.75 * metrics["boundary_band_rmse_mm"]
    if not math.isnan(metrics["base_rmse_mm"]):
        score += 0.25 * metrics["base_rmse_mm"]
    metrics["selection_score_mm"] = float(score)
    return metrics


def save_checkpoint(
    model: CompactRBFModel,
    cfg: SolverConfig,
    norm: Normalization,
    path: str,
    metrics: Dict[str, float],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": asdict(cfg),
            "normalization": asdict(norm),
            "center_type_names": CENTER_TYPE_NAMES,
            "metrics": metrics,
        },
        path,
    )


def load_state_to_model(model: CompactRBFModel, state: Dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({k: v.to(device) for k, v in state.items()})


def train_adamw(
    model: CompactRBFModel,
    tensors: Dict[str, torch.Tensor],
    masks: Dict[str, np.ndarray],
    cfg: SolverConfig,
    norm: Normalization,
    out_dir: str,
    iters: int,
    include_physics: bool,
    stage_name: str,
    start_step: int = 0,
) -> Tuple[List[Dict[str, float]], Dict[str, torch.Tensor], Dict[str, float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.adamw_weight_decay)
    history: List[Dict[str, float]] = []
    best_score = float("inf")
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_metrics: Dict[str, float] = {}

    x_surface = tensors["x_surface"]
    u_surface = tensors["u_surface"]
    w_surface = tensors["w_surface"]
    x_base = tensors["x_base"]
    x_interior = tensors["x_interior"]
    x_volume = tensors["x_volume"]
    u_volume = tensors["u_volume"]

    for it in range(1, iters + 1):
        frac = it / max(iters, 1)
        lr = cfg.lr * (cfg.lr_final / cfg.lr) ** frac
        for group in optimizer.param_groups:
            group["lr"] = lr

        surface_idx = random_batch(x_surface, cfg.surface_batch)
        base_idx = random_batch(x_base, min(len(x_base), max(1024, cfg.surface_batch // 4))) if len(x_base) > 0 else torch.empty(0, dtype=torch.long, device=x_surface.device)
        int_idx = random_batch(x_interior, cfg.interior_batch) if include_physics and len(x_interior) > 0 else torch.empty(0, dtype=torch.long, device=x_surface.device)
        vol_idx = random_batch(x_volume, cfg.volume_batch) if cfg.volume_weight > 0.0 and len(x_volume) > 0 else torch.empty(0, dtype=torch.long, device=x_surface.device)

        optimizer.zero_grad(set_to_none=True)
        loss, parts = total_loss(
            model,
            x_surface[surface_idx],
            u_surface[surface_idx],
            w_surface[surface_idx],
            x_base[base_idx] if len(base_idx) > 0 else x_base,
            x_interior[int_idx] if len(int_idx) > 0 else x_interior[:0],
            cfg,
            include_physics=include_physics,
        )
        if cfg.volume_weight > 0.0 and len(x_volume) > 0 and len(vol_idx) > 0:
            pred_volume = model(x_volume[vol_idx])
            volume = (pred_volume - u_volume[vol_idx]).pow(2).sum(dim=1).mean()
            loss = loss + cfg.volume_weight * volume
            parts["volume"] = float(volume.detach().cpu())
            parts["volume_weighted"] = float((cfg.volume_weight * volume).detach().cpu())
        else:
            parts["volume"] = 0.0
            parts["volume_weighted"] = 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        global_step = start_step + it
        if it == 1 or it % cfg.eval_interval == 0 or it == iters:
            metrics = compute_surface_metrics(
                model,
                x_surface,
                u_surface,
                masks["base"],
                masks["boundary"],
                norm,
                cfg.eval_batch,
            )
            row = {"step": global_step, "stage": stage_name, "lr": lr, **parts, **metrics}
            history.append(row)
            if metrics["selection_score_mm"] < best_score:
                best_score = metrics["selection_score_mm"]
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_metrics = metrics
                save_checkpoint(model, cfg, norm, os.path.join(out_dir, "best_model.pt"), metrics)

            print(
                f"[{stage_name}] iter {it:5d}/{iters}: "
                f"loss={parts['loss']:.4e}, data={parts['data']:.4e}, vol={parts.get('volume', 0.0):.4e}, "
                f"surface_rmse={metrics['surface_rmse_mm']:.6f} mm, "
                f"boundary_rmse={metrics['boundary_band_rmse_mm']:.6f} mm",
                flush=True,
            )

    return history, best_state, best_metrics


def run_lbfgs(
    model: CompactRBFModel,
    tensors: Dict[str, torch.Tensor],
    masks: Dict[str, np.ndarray],
    cfg: SolverConfig,
    norm: Normalization,
    out_dir: str,
    start_step: int,
) -> Tuple[List[Dict[str, float]], Dict[str, torch.Tensor], Dict[str, float]]:
    if cfg.skip_lbfgs or cfg.lbfgs_iters <= 0:
        state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        metrics = compute_surface_metrics(model, tensors["x_surface"], tensors["u_surface"], masks["base"], masks["boundary"], norm, cfg.eval_batch)
        return [], state, metrics

    x_surface = tensors["x_surface"]
    u_surface = tensors["u_surface"]
    w_surface = tensors["w_surface"]
    x_base = tensors["x_base"]
    x_interior = tensors["x_interior"]

    surf_idx = random_batch(x_surface, min(cfg.lbfgs_surface_points, len(x_surface)))
    int_idx = random_batch(x_interior, min(cfg.lbfgs_interior_points, len(x_interior))) if len(x_interior) > 0 else torch.empty(0, dtype=torch.long, device=x_surface.device)
    base_idx = random_batch(x_base, min(len(x_base), 4096)) if len(x_base) > 0 else torch.empty(0, dtype=torch.long, device=x_surface.device)

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=cfg.lbfgs_lr,
        max_iter=cfg.lbfgs_iters,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-9,
        tolerance_change=1.0e-11,
    )

    history: List[Dict[str, float]] = []
    closure_calls = {"n": 0}

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss, parts = total_loss(
            model,
            x_surface[surf_idx],
            u_surface[surf_idx],
            w_surface[surf_idx],
            x_base[base_idx] if len(base_idx) > 0 else x_base,
            x_interior[int_idx] if len(int_idx) > 0 else x_interior[:0],
            cfg,
            include_physics=not cfg.skip_physics,
        )
        loss.backward()
        closure_calls["n"] += 1
        if closure_calls["n"] == 1 or closure_calls["n"] % 10 == 0:
            print(f"[lbfgs] closure {closure_calls['n']}: loss={parts['loss']:.4e}, data={parts['data']:.4e}", flush=True)
        return loss

    optimizer.step(closure)
    metrics = compute_surface_metrics(model, x_surface, u_surface, masks["base"], masks["boundary"], norm, cfg.eval_batch)
    loss, parts = total_loss(
        model,
        x_surface[surf_idx],
        u_surface[surf_idx],
        w_surface[surf_idx],
        x_base[base_idx] if len(base_idx) > 0 else x_base,
        x_interior[int_idx] if len(int_idx) > 0 else x_interior[:0],
        cfg,
        include_physics=not cfg.skip_physics,
    )
    row = {"step": start_step + cfg.lbfgs_iters, "stage": "lbfgs", "lr": cfg.lbfgs_lr, **parts, **metrics}
    history.append(row)
    save_checkpoint(model, cfg, norm, os.path.join(out_dir, "best_model.pt"), metrics)
    state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    print(
        f"[lbfgs] done: surface_rmse={metrics['surface_rmse_mm']:.6f} mm, "
        f"boundary_rmse={metrics['boundary_band_rmse_mm']:.6f} mm",
        flush=True,
    )
    return history, state, metrics


@torch.no_grad()
def residuals_on_surface(model: CompactRBFModel, x_surface: torch.Tensor, u_surface: torch.Tensor, batch_size: int) -> np.ndarray:
    pred = predict_displacement_norm(model, x_surface, batch_size)
    return torch.linalg.norm(pred - u_surface, dim=1).detach().cpu().numpy()


@torch.no_grad()
def evaluate_points(
    model: CompactRBFModel,
    x_norm_np: np.ndarray,
    device: torch.device,
    batch_size: int,
    green_strain: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = to_torch(x_norm_np, device)
    u_chunks: List[np.ndarray] = []
    vm_chunks: List[np.ndarray] = []
    j_chunks: List[np.ndarray] = []
    eye = torch.eye(3, dtype=DTYPE, device=device)[None, :, :]
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size]
        ub, grad = model.forward_with_grad(xb, need_grad=True)
        f = eye + grad
        j = torch.det(f)
        if green_strain:
            c = torch.einsum("nki,nkj->nij", f, f)
            eps = 0.5 * (c - eye)
        else:
            eps = 0.5 * (grad + grad.transpose(1, 2))
        tr = torch.einsum("nii->n", eps)
        dev = eps - tr[:, None, None] * eye / 3.0
        vm = torch.sqrt((1.5 * torch.einsum("nij,nij->n", dev, dev)).clamp_min(0.0))
        u_chunks.append(ub.detach().cpu().numpy())
        vm_chunks.append(vm.detach().cpu().numpy())
        j_chunks.append(j.detach().cpu().numpy())
    return np.concatenate(u_chunks), np.concatenate(vm_chunks), np.concatenate(j_chunks)


def save_center_outputs(model: CompactRBFModel, norm: Normalization, out_dir: str) -> None:
    centers_norm = model.centers.detach().cpu().numpy()
    centers_mm = norm.denormalize_points(centers_norm)
    radii_mm = model.radii.detach().cpu().numpy() * norm.scale_mm
    types = model.center_types.detach().cpu().numpy()
    data = {
        "Points:0": centers_mm[:, 0],
        "Points:1": centers_mm[:, 1],
        "Points:2": centers_mm[:, 2],
        "support_radius_mm": radii_mm,
        "center_type_id": types.astype(float),
    }
    for type_id, name in enumerate(CENTER_TYPE_NAMES):
        data[f"is_{name}"] = (types == type_id).astype(float)
    save_csv_and_vtp(data, out_dir, "rbf_centers_gpu", verbose=True)


def save_training_history(history: List[Dict[str, float]], out_dir: str) -> None:
    if not history:
        return
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "training_history.csv"), index=False)


def save_json(path: str, obj: Dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def find_column(df: pd.DataFrame, name: str) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    return lower.get(name.lower())


def sample_gt_points_mm(
    gt_csv: str,
    count: int,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """
    Fast sampling from ANSYS CSV nodes.

    These points are more physically meaningful than random chord points and
    much faster than mesh.contains() rejection sampling.
    """
    if not gt_csv or not os.path.exists(gt_csv) or count <= 0:
        return None

    try:
        df = pd.read_csv(gt_csv, usecols=lambda c: c.upper() in ("LOCX", "LOCY", "LOCZ"))
    except Exception:
        return None

    lower = {c.lower(): c for c in df.columns}
    required = ["locx", "locy", "locz"]
    if any(c not in lower for c in required):
        return None

    pts = np.column_stack([
        df[lower["locx"]].to_numpy(dtype=np.float64),
        df[lower["locy"]].to_numpy(dtype=np.float64),
        df[lower["locz"]].to_numpy(dtype=np.float64),
    ]) * 1000.0

    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return None

    replace = count > len(pts)
    idx = rng.choice(len(pts), size=count, replace=replace)
    return pts[idx].astype(np.float32)



def load_ground_truth(gt_csv: str) -> Optional[Dict[str, np.ndarray]]:
    if not gt_csv or not os.path.exists(gt_csv):
        return None
    df = pd.read_csv(gt_csv)
    required = ["LOCX", "LOCY", "LOCZ", "UX", "UY", "UZ", "DEFX", "DEFY", "DEFZ"]
    missing = [c for c in required if find_column(df, c) is None]
    if missing:
        raise ValueError(f"Ground-truth CSV is missing columns: {missing}")

    loc = np.column_stack([df[find_column(df, c)].to_numpy(dtype=np.float64) for c in ("LOCX", "LOCY", "LOCZ")]) * 1000.0
    disp = np.column_stack([df[find_column(df, c)].to_numpy(dtype=np.float64) for c in ("UX", "UY", "UZ")]) * 1000.0
    deformed = np.column_stack([df[find_column(df, c)].to_numpy(dtype=np.float64) for c in ("DEFX", "DEFY", "DEFZ")]) * 1000.0
    gt = {"loc_mm": loc, "disp_mm": disp, "deformed_mm": deformed}
    for optional in ("strain", "stress", "deformation"):
        col = find_column(df, optional)
        if col is not None:
            values = df[col].to_numpy(dtype=np.float64)
            if optional == "deformation":
                values = values * 1000.0
            gt[optional] = values
    return gt


def displacement_metrics(error_mag: np.ndarray, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_mae_mm": float(np.mean(error_mag)),
        f"{prefix}_median_mm": float(np.median(error_mag)),
        f"{prefix}_rmse_mm": float(np.sqrt(np.mean(error_mag * error_mag))),
        f"{prefix}_p95_mm": float(np.percentile(error_mag, 95.0)),
        f"{prefix}_max_mm": float(np.max(error_mag)),
    }


def save_surface_reconstruction(
    model: CompactRBFModel,
    v_ref_mm: np.ndarray,
    target_disp_mm: np.ndarray,
    norm: Normalization,
    device: torch.device,
    cfg: SolverConfig,
    out_dir: str,
) -> Dict[str, float]:
    x_norm = norm.normalize_points(v_ref_mm)
    u_norm, vm, jac = evaluate_points(model, x_norm, device, cfg.eval_batch, green_strain=cfg.green_strain)
    u_mm = norm.denormalize_displacements(u_norm)
    pred_points = v_ref_mm + u_mm
    err = u_mm - target_disp_mm
    err_mag = np.linalg.norm(err, axis=1)
    target_mag = np.linalg.norm(target_disp_mm, axis=1)
    pred_mag = np.linalg.norm(u_mm, axis=1)

    data = {
        "Points:0": pred_points[:, 0],
        "Points:1": pred_points[:, 1],
        "Points:2": pred_points[:, 2],
        "original_x": v_ref_mm[:, 0],
        "original_y": v_ref_mm[:, 1],
        "original_z": v_ref_mm[:, 2],
        "displacement_x": u_mm[:, 0],
        "displacement_y": u_mm[:, 1],
        "displacement_z": u_mm[:, 2],
        "displacement_magnitude": pred_mag,
        "strain": vm,
        "jacobian": jac,
        "target_disp_x": target_disp_mm[:, 0],
        "target_disp_y": target_disp_mm[:, 1],
        "target_disp_z": target_disp_mm[:, 2],
        "target_disp_mag": target_mag,
        "surface_disp_error_x": err[:, 0],
        "surface_disp_error_y": err[:, 1],
        "surface_disp_error_z": err[:, 2],
        "surface_disp_error_mag": err_mag,
    }
    save_csv_and_vtp(data, out_dir, "lv_reconstruction", verbose=True)
    return displacement_metrics(err_mag, "surface_stl")


def save_ground_truth_comparison(
    model: CompactRBFModel,
    gt: Dict[str, np.ndarray],
    norm: Normalization,
    device: torch.device,
    cfg: SolverConfig,
    out_dir: str,
) -> Dict[str, float]:
    x_norm = norm.normalize_points(gt["loc_mm"])
    u_norm, vm_pred, jac = evaluate_points(model, x_norm, device, cfg.eval_batch, green_strain=cfg.green_strain)
    u_pred_mm = norm.denormalize_displacements(u_norm)
    pred_mag = np.linalg.norm(u_pred_mm, axis=1)
    gt_mag = np.linalg.norm(gt["disp_mm"], axis=1)
    disp_error = u_pred_mm - gt["disp_mm"]
    disp_error_mag = np.linalg.norm(disp_error, axis=1)
    disp_rel = np.zeros_like(disp_error_mag)
    nz = gt_mag > 1.0e-12
    disp_rel[nz] = disp_error_mag[nz] / gt_mag[nz]

    max_gt_def = float(np.max(gt_mag)) if len(gt_mag) > 0 else 1.0
    max_gt_def = max(max_gt_def, 1.0e-12)
    disp_error_global_percent = disp_error_mag / max_gt_def * 100.0

    data = {
        "Points:0": gt["deformed_mm"][:, 0],
        "Points:1": gt["deformed_mm"][:, 1],
        "Points:2": gt["deformed_mm"][:, 2],
        "original_x": gt["loc_mm"][:, 0],
        "original_y": gt["loc_mm"][:, 1],
        "original_z": gt["loc_mm"][:, 2],
        "pred_disp_x": u_pred_mm[:, 0],
        "pred_disp_y": u_pred_mm[:, 1],
        "pred_disp_z": u_pred_mm[:, 2],
        "pred_disp_mag": pred_mag,
        "pred_strain": vm_pred,
        "pred_jacobian": jac,
        "gt_disp_x": gt["disp_mm"][:, 0],
        "gt_disp_y": gt["disp_mm"][:, 1],
        "gt_disp_z": gt["disp_mm"][:, 2],
        "gt_disp_mag": gt_mag,
        "gt_deformation": gt.get("deformation", gt_mag),
        "disp_error_x": disp_error[:, 0],
        "disp_error_y": disp_error[:, 1],
        "disp_error_z": disp_error[:, 2],
        "disp_error_mag": disp_error_mag,
        "disp_rel_error": disp_rel,
        "disp_error_global_percent": disp_error_global_percent,
    }

    if "strain" in gt:
        strain_error = vm_pred - gt["strain"]
        data["gt_strain"] = gt["strain"]
        data["strain_error"] = strain_error
        data["strain_error_abs"] = np.abs(strain_error)
        strain_rel = np.zeros_like(strain_error)
        mask = np.abs(gt["strain"]) > 1.0e-12
        strain_rel[mask] = strain_error[mask] / gt["strain"][mask]
        data["strain_rel_error"] = strain_rel
    if "stress" in gt:
        data["gt_stress"] = gt["stress"]

    save_csv_and_vtp(data, out_dir, "ground_truth_comparison", verbose=True)

    metrics = displacement_metrics(disp_error_mag, "gt_disp")
    metrics.update({
        "gt_max_deformation_mm": float(max_gt_def),
        "gt_global_percent_rmse": float(np.sqrt(np.mean(disp_error_mag * disp_error_mag)) / max_gt_def * 100.0),
        "gt_global_percent_mae": float(np.mean(disp_error_mag) / max_gt_def * 100.0),
        "gt_global_percent_median": float(np.median(disp_error_mag) / max_gt_def * 100.0),
        "gt_global_percent_p95": float(np.percentile(disp_error_mag, 95.0) / max_gt_def * 100.0),
        "gt_global_percent_max": float(np.max(disp_error_mag) / max_gt_def * 100.0),
    })
    z_norm = x_norm[:, 2]
    base_tol_norm = cfg.base_tol_mm / norm.scale_mm
    base_mask, boundary_mask = make_base_and_boundary_masks(x_norm, float(np.max(z_norm)), base_tol_norm, cfg.boundary_band_frac)
    if boundary_mask.any():
        metrics.update(displacement_metrics(disp_error_mag[boundary_mask], "gt_boundary_band_disp"))
    if base_mask.any():
        metrics.update(displacement_metrics(disp_error_mag[base_mask], "gt_base_disp"))
    return metrics


def save_volume_results(
    model: CompactRBFModel,
    mesh_ref: trimesh.Trimesh,
    norm: Normalization,
    device: torch.device,
    cfg: SolverConfig,
    rng: np.random.Generator,
    out_dir: str,
) -> None:
    volume_mm = sample_gt_points_mm(cfg.gt_csv, cfg.volume_eval_points, rng)
    if volume_mm is not None:
        print(f"[info] Using GT CSV nodes for volume output points: {len(volume_mm)} points", flush=True)
    else:
        volume_mm = sample_volume_points(mesh_ref, cfg.volume_eval_points, rng)
    x_norm = norm.normalize_points(volume_mm)
    u_norm, vm, jac = evaluate_points(model, x_norm, device, cfg.eval_batch, green_strain=cfg.green_strain)
    u_mm = norm.denormalize_displacements(u_norm)
    pred_points = volume_mm + u_mm
    data = {
        "Points:0": pred_points[:, 0],
        "Points:1": pred_points[:, 1],
        "Points:2": pred_points[:, 2],
        "original_x": volume_mm[:, 0],
        "original_y": volume_mm[:, 1],
        "original_z": volume_mm[:, 2],
        "strain": vm,
        "jacobian": jac,
        "displacement_x": u_mm[:, 0],
        "displacement_y": u_mm[:, 1],
        "displacement_z": u_mm[:, 2],
        "displacement_magnitude": np.linalg.norm(u_mm, axis=1),
    }
    save_csv_and_vtp(data, out_dir, "volume_results", verbose=True)


def build_model(
    centers: np.ndarray,
    radii: np.ndarray,
    types: np.ndarray,
    cfg: SolverConfig,
    norm: Normalization,
    x_norm: np.ndarray,
    u_norm: np.ndarray,
    rng: np.random.Generator,
) -> CompactRBFModel:
    affine, bias = fit_affine_initialization(x_norm, u_norm, max_points=60000, rng=rng)
    z_max_norm = float(np.max(x_norm[:, 2]))
    model = CompactRBFModel(
        centers=centers,
        radii=radii,
        center_types=types,
        topk=cfg.topk,
        hard_base=cfg.hard_base,
        base_axis=2,
        base_value=z_max_norm,
        base_blend=cfg.base_blend_frac,
        affine_init=affine,
        bias_init=bias,
    )
    return model



def make_tensors(
    x_norm: np.ndarray,
    u_norm: np.ndarray,
    weights: np.ndarray,
    x_interior_norm: np.ndarray,
    base_mask: np.ndarray,
    device: torch.device,
    x_volume_norm: Optional[np.ndarray] = None,
    u_volume_norm: Optional[np.ndarray] = None,
) -> Dict[str, torch.Tensor]:
    if x_volume_norm is None or u_volume_norm is None or len(x_volume_norm) == 0:
        x_volume_norm = np.empty((0, 3), dtype=np.float32)
        u_volume_norm = np.empty((0, 3), dtype=np.float32)

    return {
        "x_surface": to_torch(x_norm, device),
        "u_surface": to_torch(u_norm, device),
        "w_surface": to_torch(weights, device),
        "x_base": to_torch(x_norm[base_mask], device),
        "x_interior": to_torch(x_interior_norm, device),
        "x_volume": to_torch(x_volume_norm, device),
        "u_volume": to_torch(u_volume_norm, device),
    }


def run_solver(cfg: SolverConfig) -> Dict[str, float]:
    os.makedirs(cfg.out, exist_ok=True)
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    if cfg.device == "cuda" and device.type != "cuda":
        print("[warn] CUDA requested but not available. Falling back to CPU.", flush=True)
    print(f"[info] Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"[info] GPU: {torch.cuda.get_device_name(device)}", flush=True)

    mesh_ref, mesh_def, v_ref_mm, v_def_mm = load_mesh_pair(cfg.ref, cfg.defo)
    target_disp_mm = v_def_mm - v_ref_mm
    norm = Normalization.from_points(v_ref_mm)
    x_norm = norm.normalize_points(v_ref_mm)
    u_norm = norm.normalize_displacements(target_disp_mm)
    z_max_norm = float(np.max(x_norm[:, 2]))
    base_tol_norm = cfg.base_tol_mm / norm.scale_mm
    base_mask, boundary_mask = make_base_and_boundary_masks(x_norm, z_max_norm, base_tol_norm, cfg.boundary_band_frac)
    weights = make_surface_weights(base_mask, boundary_mask, cfg)

    print(f"[info] Loaded LV surface: {len(v_ref_mm)} vertices, {len(mesh_ref.faces)} faces", flush=True)
    print(f"[info] Coordinate scale: {norm.scale_mm:.6f} mm", flush=True)
    print(f"[info] Base vertices: {int(base_mask.sum())}; boundary-band vertices: {int(boundary_mask.sum())}", flush=True)
    print(f"[info] Displacement magnitude range: {np.linalg.norm(target_disp_mm, axis=1).min():.6f} to {np.linalg.norm(target_disp_mm, axis=1).max():.6f} mm", flush=True)

    t0_centers = time.time()
    centers, radii, types = build_initial_centers(mesh_ref, x_norm, base_mask, boundary_mask, cfg, rng, norm)
    print(f"[time] Initial center construction: {(time.time() - t0_centers):.2f} s", flush=True)

    t0_interior = time.time()
    interior_mm = sample_gt_points_mm(cfg.gt_csv, cfg.interior_points, rng)
    if interior_mm is not None:
        print(f"[info] Using GT CSV nodes for interior physics points: {len(interior_mm)} points", flush=True)
    else:
        print("[warn] GT CSV node sampling unavailable; falling back to mesh volume sampling", flush=True)
        interior_mm = sample_volume_points(mesh_ref, cfg.interior_points, rng, fallback_surface=v_ref_mm)
    print(f"[time] Interior point sampling: {(time.time() - t0_interior):.2f} s", flush=True)

    x_interior_norm = norm.normalize_points(interior_mm)

    gt_for_volume = load_ground_truth(cfg.gt_csv) if cfg.volume_weight > 0.0 else None
    if gt_for_volume is not None:
        x_volume_norm = norm.normalize_points(gt_for_volume["loc_mm"])
        u_volume_norm = norm.normalize_displacements(gt_for_volume["disp_mm"])
        print(
            f"[info] Using supervised GT volume displacement loss: "
            f"{len(x_volume_norm)} points, weight={cfg.volume_weight}",
            flush=True,
        )
    else:
        x_volume_norm = np.empty((0, 3), dtype=np.float32)
        u_volume_norm = np.empty((0, 3), dtype=np.float32)

    masks = {"base": base_mask, "boundary": boundary_mask}
    tensors = make_tensors(
        x_norm,
        u_norm,
        weights,
        x_interior_norm,
        base_mask,
        device,
        x_volume_norm,
        u_volume_norm,
    )

    history: List[Dict[str, float]] = []
    model = build_model(centers, radii, types, cfg, norm, x_norm, u_norm, rng).to(device)

    if not cfg.skip_adaptive and cfg.adaptive_centers > 0 and cfg.prefit_iters > 0:
        print("[info] Stage 1: AdamW displacement prefit for adaptive center discovery", flush=True)
        pre_hist, pre_state, _ = train_adamw(
            model,
            tensors,
            masks,
            cfg,
            norm,
            cfg.out,
            cfg.prefit_iters,
            include_physics=False,
            stage_name="prefit",
        )
        history.extend(pre_hist)
        load_state_to_model(model, pre_state, device)
        # Method 2:
        # Use volume/GT residuals for adaptive center placement when supervised
        # volume data are available. This targets interior high-error regions,
        # not only surface residuals.
        if cfg.volume_weight > 0.0 and "x_volume" in tensors and len(tensors["x_volume"]) > 0:
            print("[info] Computing volume residuals for adaptive center placement", flush=True)
            residual = residuals_on_surface(
                model,
                tensors["x_volume"],
                tensors["u_volume"],
                cfg.eval_batch,
            )

            residual_mm = residual * norm.scale_mm
            print(
                f"[info] Volume residual before adaptive centers: "
                f"mean={residual_mm.mean():.6f} mm, "
                f"p95={np.percentile(residual_mm, 95):.6f} mm, "
                f"max={residual_mm.max():.6f} mm",
                flush=True,
            )

            # x_volume_norm corresponds to GT CSV locations in normalized coordinates.
            # Adaptive centers are therefore placed inside the body where the volume
            # displacement error is largest.
            centers2, radii2, types2 = append_adaptive_centers(
                centers,
                radii,
                types,
                x_volume_norm,
                residual,
                cfg,
                rng,
            )
        else:
            print("[info] No volume-supervised residual available; using surface residuals for adaptive centers", flush=True)
            residual = residuals_on_surface(
                model,
                tensors["x_surface"],
                tensors["u_surface"],
                cfg.eval_batch,
            )
            centers2, radii2, types2 = append_adaptive_centers(
                centers,
                radii,
                types,
                x_norm,
                residual,
                cfg,
                rng,
            )

        old_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        model = build_model(centers2, radii2, types2, cfg, norm, x_norm, u_norm, rng).to(device)
        with torch.no_grad():
            old_m = old_state["weights"].shape[0]
            model.weights[:old_m].copy_(old_state["weights"].to(device))
            model.affine.copy_(old_state["affine"].to(device))
            model.bias.copy_(old_state["bias"].to(device))
        centers, radii, types = centers2, radii2, types2
        tensors = make_tensors(
            x_norm,
            u_norm,
            weights,
            x_interior_norm,
            base_mask,
            device,
            x_volume_norm,
            u_volume_norm,
        )

    print(
        "[info] Final centers: "
        + ", ".join(f"{name}={int(np.sum(types == i))}" for i, name in enumerate(CENTER_TYPE_NAMES))
        + f", total={len(types)}",
        flush=True,
    )
    save_center_outputs(model, norm, cfg.out)

    print("[info] Stage 2: AdamW displacement + physics fine-tuning", flush=True)
    fit_hist, best_state, best_metrics = train_adamw(
        model,
        tensors,
        masks,
        cfg,
        norm,
        cfg.out,
        cfg.fit_iters,
        include_physics=not cfg.skip_physics,
        stage_name="physics_adamw",
        start_step=len(history),
    )
    history.extend(fit_hist)
    load_state_to_model(model, best_state, device)

    print("[info] Stage 3: L-BFGS polishing", flush=True)
    lbfgs_hist, lbfgs_state, lbfgs_metrics = run_lbfgs(
        model,
        tensors,
        masks,
        cfg,
        norm,
        cfg.out,
        start_step=len(history),
    )
    history.extend(lbfgs_hist)
    if lbfgs_metrics.get("selection_score_mm", float("inf")) <= best_metrics.get("selection_score_mm", float("inf")):
        load_state_to_model(model, lbfgs_state, device)
        best_metrics = lbfgs_metrics
    else:
        load_state_to_model(model, best_state, device)

    save_training_history(history, cfg.out)
    save_checkpoint(model, cfg, norm, os.path.join(cfg.out, "best_model.pt"), best_metrics)

    print("[info] Saving compatible reconstruction outputs", flush=True)
    surface_metrics = save_surface_reconstruction(model, v_ref_mm, target_disp_mm, norm, device, cfg, cfg.out)
    gt = load_ground_truth(cfg.gt_csv)
    gt_metrics: Dict[str, float] = {}
    if gt is not None:
        gt_metrics = save_ground_truth_comparison(model, gt, norm, device, cfg, cfg.out)
    else:
        print(f"[warn] Ground-truth CSV not found: {cfg.gt_csv}", flush=True)
    save_volume_results(model, mesh_ref, norm, device, cfg, rng, cfg.out)

    metrics = {"best_training": best_metrics, "surface_stl": surface_metrics, "ground_truth": gt_metrics}
    save_json(os.path.join(cfg.out, "boundary_metrics.json"), metrics)
    save_json(os.path.join(cfg.out, "run_config.json"), asdict(cfg))

    print("[done] Robust GPU RBF LV reconstruction complete", flush=True)
    print(f"[done] Results: {cfg.out}", flush=True)
    print(
        f"[done] Surface STL RMSE: {surface_metrics['surface_stl_rmse_mm']:.6f} mm; "
        f"GT RMSE: {gt_metrics.get('gt_disp_rmse_mm', float('nan')):.6f} mm",
        flush=True,
    )
    return metrics


def make_parser() -> argparse.ArgumentParser:
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Robust GPU hierarchical compact-support RBF LV reconstruction")
    parser.add_argument("--base-dir", default=repo_dir)
    parser.add_argument("--ref", default=None)
    parser.add_argument("--defo", default=None)
    parser.add_argument("--gt-csv", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=234)
    parser.add_argument("--coarse-centers", type=int, default=1800)
    parser.add_argument("--surface-centers", type=int, default=2600)
    parser.add_argument("--boundary-centers", type=int, default=1400)
    parser.add_argument("--adaptive-centers", type=int, default=2400)
    parser.add_argument("--interior-points", type=int, default=20000)
    parser.add_argument("--volume-eval-points", type=int, default=8000)
    parser.add_argument("--topk", type=int, default=96)
    parser.add_argument("--prefit-iters", type=int, default=1200)
    parser.add_argument("--fit-iters", type=int, default=3500)
    parser.add_argument("--lbfgs-iters", type=int, default=60)
    parser.add_argument("--surface-batch", type=int, default=8192)
    parser.add_argument("--interior-batch", type=int, default=4096)
    parser.add_argument("--eval-batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--lr-final", type=float, default=2.0e-4)
    parser.add_argument("--lbfgs-lr", type=float, default=0.6)
    parser.add_argument("--adamw-weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--support-multiplier-coarse", type=float, default=3.5)
    parser.add_argument("--support-multiplier-surface", type=float, default=2.0)
    parser.add_argument("--support-multiplier-boundary", type=float, default=1.35)
    parser.add_argument("--support-multiplier-adaptive", type=float, default=1.25)
    parser.add_argument("--min-support-radius", type=float, default=0.018)
    parser.add_argument("--boundary-band-frac", type=float, default=0.08)
    parser.add_argument("--base-tol-mm", type=float, default=0.5)
    parser.add_argument("--hard-base", dest="hard_base", action="store_true", default=True)
    parser.add_argument("--no-hard-base", dest="hard_base", action="store_false")
    parser.add_argument("--base-blend-frac", type=float, default=0.035)
    parser.add_argument("--boundary-data-weight", type=float, default=8.0)
    parser.add_argument("--base-data-weight", type=float, default=60.0)
    parser.add_argument("--soft-base-weight", type=float, default=80.0)
    parser.add_argument("--incomp-weight", type=float, default=2.0e-2)
    parser.add_argument("--neo-weight", type=float, default=2.0e-3)
    parser.add_argument("--smooth-weight", type=float, default=1.0e-3)
    parser.add_argument("--weight-reg", type=float, default=3.0e-6)
    parser.add_argument("--jacobian-floor", type=float, default=0.08)
    parser.add_argument("--kappa-ratio", type=float, default=20.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--lbfgs-surface-points", type=int, default=16000)
    parser.add_argument("--lbfgs-interior-points", type=int, default=4096)
    parser.add_argument("--skip-adaptive", action="store_true")
    parser.add_argument("--skip-physics", action="store_true")
    parser.add_argument("--skip-lbfgs", action="store_true")
    parser.add_argument("--linear-strain", dest="green_strain", action="store_false", default=True)
    parser.add_argument("--volume-weight", type=float, default=0.0)
    parser.add_argument("--volume-batch", type=int, default=65536)
    return parser


def config_from_args(args: argparse.Namespace) -> SolverConfig:
    base_dir = os.path.abspath(args.base_dir)
    ref = args.ref or os.path.join(base_dir, "LV_static_100k_nodes", "undeformed.stl")
    defo = args.defo or os.path.join(base_dir, "LV_static_100k_nodes", "LV_deformed_cube_from_csv_100k.stl")
    gt_csv = args.gt_csv or os.path.join(base_dir, "LV_merged_ansys_data_100k_nodes.csv")
    out = args.out or os.path.join(base_dir, "lv_reconstruction_results_gpu")

    return SolverConfig(
        base_dir=base_dir,
        ref=os.path.abspath(ref),
        defo=os.path.abspath(defo),
        gt_csv=os.path.abspath(gt_csv),
        out=os.path.abspath(out),
        device=args.device,
        seed=args.seed,
        coarse_centers=args.coarse_centers,
        surface_centers=args.surface_centers,
        boundary_centers=args.boundary_centers,
        adaptive_centers=args.adaptive_centers,
        interior_points=args.interior_points,
        volume_eval_points=args.volume_eval_points,
        topk=args.topk,
        prefit_iters=args.prefit_iters,
        fit_iters=args.fit_iters,
        lbfgs_iters=args.lbfgs_iters,
        surface_batch=args.surface_batch,
        interior_batch=args.interior_batch,
        eval_batch=args.eval_batch,
        lr=args.lr,
        lr_final=args.lr_final,
        lbfgs_lr=args.lbfgs_lr,
        adamw_weight_decay=args.adamw_weight_decay,
        support_multiplier_coarse=args.support_multiplier_coarse,
        support_multiplier_surface=args.support_multiplier_surface,
        support_multiplier_boundary=args.support_multiplier_boundary,
        support_multiplier_adaptive=args.support_multiplier_adaptive,
        min_support_radius=args.min_support_radius,
        boundary_band_frac=args.boundary_band_frac,
        base_tol_mm=args.base_tol_mm,
        hard_base=args.hard_base,
        base_blend_frac=args.base_blend_frac,
        boundary_data_weight=args.boundary_data_weight,
        base_data_weight=args.base_data_weight,
        soft_base_weight=args.soft_base_weight,
        incomp_weight=args.incomp_weight,
        neo_weight=args.neo_weight,
        smooth_weight=args.smooth_weight,
        weight_reg=args.weight_reg,
        jacobian_floor=args.jacobian_floor,
        kappa_ratio=args.kappa_ratio,
        eval_interval=args.eval_interval,
        lbfgs_surface_points=args.lbfgs_surface_points,
        lbfgs_interior_points=args.lbfgs_interior_points,
        skip_adaptive=args.skip_adaptive,
        skip_physics=args.skip_physics,
        skip_lbfgs=args.skip_lbfgs,
        green_strain=args.green_strain,
        volume_weight=args.volume_weight,
        volume_batch=args.volume_batch,
    )


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    start = time.time()
    run_solver(cfg)
    elapsed = time.time() - start
    print(f"[done] Elapsed: {elapsed / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
