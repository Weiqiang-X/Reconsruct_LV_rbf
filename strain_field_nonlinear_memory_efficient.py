#!/usr/bin/env python3
"""
Hyperelastic RBF Deformation Analysis with Physics Constraints
- Surface RBFs: Boundary condition fitting
- Volume RBFs: Two-layer (coarse + fine) for multi-scale deformation
- Physics: Linear elasticity (Cauchy) OR Nonlinear hyperelastic (Neo-Hookean)
- Incompressibility: J - 1 = 0 constraint
- Bottom BC: Fixed bottom face
"""

import os
import math
import numpy as np
import pandas as pd
import trimesh
import torch
import vtk
from vtk.util.numpy_support import numpy_to_vtk

import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
from vtp_utils import save_csv_and_vtp

from sklearn.cluster import DBSCAN

DTYPE = torch.float32

# CACHE FUNCTIONS (only addition to original)
import hashlib
def get_cache(path, n, r, seed, typ):
    h = hashlib.md5(f"{path}_{n}_{r}_{seed}_{typ}".encode()).hexdigest()[:8]
    return f"rbf_{typ}_{n}_{h}.npz"

def save_cache(p, c, s):
    np.savez_compressed(p, centers=c, sigmas=s)
    print(f"[cache] saved {p}")

def load_cache(p):
    d = np.load(p)
    print(f"[cache] loaded {p}")
    return d["centers"], d["sigmas"]

import sys
import os
os.environ['PYTHONUNBUFFERED'] = '1'
sys.stdout.reconfigure(line_buffering=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def to_torch(x, device):
    """Convert numpy array to torch tensor."""
    return torch.as_tensor(x, dtype=DTYPE, device=device)

def auto_sigma(centres: torch.Tensor, k: int = 6, r_multiplier: float = 2.0) -> torch.Tensor:
    """Compute RBF widths based on nearest neighbor distances."""
    if centres.shape[0] <= 1:
        return torch.ones(centres.shape[0], device=centres.device, dtype=DTYPE)
    
    with torch.no_grad():
        d = torch.cdist(centres, centres)
        k_actual = min(k+1, centres.shape[0])
        vals, _ = torch.topk(d, k=k_actual, largest=False)
        nn_mean = vals[:, 1:].mean(dim=1)
        # Safety check for zero distances
        nn_mean = torch.clamp(nn_mean, min=1e-6)
    return nn_mean * r_multiplier

# ============================================================================
# RBF KERNEL FUNCTIONS
# ============================================================================

def gaussian_phi(dist: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Gaussian RBF: φ(r) = exp(-r²/(2σ²))"""
    s2 = sigma[None, :] ** 2
    return torch.exp(-0.5 * (dist ** 2) / s2)

def gaussian_grad_phi(P: torch.Tensor, C: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Gradient of Gaussian RBF: ∇φ = -φ(r) * (P-C)/σ²"""
    dist = torch.cdist(P, C)
    phi = gaussian_phi(dist, sigma)
    diff = P[:, None, :] - C[None, :, :]
    invs2 = (1.0 / (sigma ** 2))[None, :, None]
    grad = -(phi[:, :, None]) * invs2 * diff
    return grad

# ============================================================================
# PHYSICS CONSTRAINTS
# ============================================================================

def linear_elasticity_constraint(P: torch.Tensor, 
                                 C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                                 sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                                 W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                                 mu: float, lam: float) -> torch.Tensor:
    """
    Linear elasticity (Cauchy strain): σ = 2μ*ε + λ*tr(ε)*I
    Strain energy: W = μ*tr(ε²) + (λ/2)*tr(ε)²
    """
    # Compute gradients from all three RBF layers
    grad_phi_surf = gaussian_grad_phi(P, C_surf, sigma_surf)
    grad_phi_coarse = gaussian_grad_phi(P, C_coarse, sigma_coarse)
    grad_phi_fine = gaussian_grad_phi(P, C_fine, sigma_fine)
    
    grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
    grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
    grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
    grad_u = grad_u_surf + grad_u_coarse + grad_u_fine  # [N, 3, 3]
    
    # Linear strain: ε = (∇u + ∇u^T)/2
    eps = 0.5 * (grad_u + grad_u.transpose(1, 2))
    
    # Trace and strain energy
    tr_eps = torch.einsum('nii->n', eps)
    eps_squared = torch.einsum('nij,nij->n', eps, eps)
    W_energy = mu * eps_squared + 0.5 * lam * (tr_eps ** 2)
    
    return W_energy.mean()

def neo_hookean_constraint(P: torch.Tensor,
                          C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                          sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                          W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                          mu: float, K: float) -> torch.Tensor:
    """
    Neo-Hookean hyperelastic: W = (μ/2)(I₁ - 3) + (K/2)(J - 1)²
    Where: I₁ = tr(C), J = det(F), C = F^T F, F = I + ∇u
    """
    # Compute gradients from all three RBF layers
    grad_phi_surf = gaussian_grad_phi(P, C_surf, sigma_surf)
    grad_phi_coarse = gaussian_grad_phi(P, C_coarse, sigma_coarse)
    grad_phi_fine = gaussian_grad_phi(P, C_fine, sigma_fine)
    
    grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
    grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
    grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
    grad_u = grad_u_surf + grad_u_coarse + grad_u_fine  # [N, 3, 3]
    
    # Deformation gradient: F = I + ∇u
    I = torch.eye(3, dtype=DTYPE, device=P.device)[None, :, :]
    F = I + grad_u
    
    # Numerical stability: clamp F to prevent singular deformation
    F = torch.clamp(F, min=-10.0, max=10.0)
    
    # Jacobian with numerical stability
    J = torch.det(F)
    J = torch.clamp(J, min=1e-6, max=1e6)  # Prevent negative/zero/extreme determinants
    
    # Right Cauchy-Green: C = F^T F
    C_tensor = torch.einsum('nij,nkj->nik', F, F)
    
    # First invariant with physical constraint
    I1 = torch.einsum('nii->n', C_tensor)
    I1 = torch.clamp(I1, min=3.0, max=1e6)  # Physical constraint: I1 >= 3
    
    # Neo-Hookean energy with numerical stability
    W_energy = (mu / 2.0) * (I1 - 3.0) + (K / 2.0) * (J - 1.0)**2
    
    # Clamp energy to prevent extreme values
    W_energy = torch.clamp(W_energy, max=1e6)
    
    return W_energy.mean()
                                                                                                                                                                                                                                                
def incompressibility_constraint(P: torch.Tensor,
                                 C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                                 sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                                 W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor) -> torch.Tensor:
    """
    Incompressibility: J - 1 = 0 or det(F) = 1
    """
    # Compute gradients from all three RBF layers
    grad_phi_surf = gaussian_grad_phi(P, C_surf, sigma_surf)
    grad_phi_coarse = gaussian_grad_phi(P, C_coarse, sigma_coarse)
    grad_phi_fine = gaussian_grad_phi(P, C_fine, sigma_fine)
    
    grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
    grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
    grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
    grad_u = grad_u_surf + grad_u_coarse + grad_u_fine
    
    # Deformation gradient
    I = torch.eye(3, dtype=DTYPE, device=P.device)[None, :, :]
    F = I + grad_u
    
    # Jacobian
    J = torch.det(F)
    
    return ((J - 1.0)**2).mean()

def bottom_boundary_constraint(P_bottom: torch.Tensor,
                              C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                              sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                              W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                              batch_size: int = 5000) -> torch.Tensor:
    """Bottom boundary: u = 0 at Y_min (fixed bottom face)."""
    if P_bottom.shape[0] == 0:
        return torch.tensor(0.0, device=P_bottom.device)
    
    N = P_bottom.shape[0]
    total_loss = 0.0
    
    for i in range(0, N, batch_size):
        end_idx = min(i + batch_size, N)
        P_batch = P_bottom[i:end_idx]
        
        # All three RBF contributions
        dist_surf = torch.cdist(P_batch, C_surf)
        dist_coarse = torch.cdist(P_batch, C_coarse)
        dist_fine = torch.cdist(P_batch, C_fine)
        
        A_surf = gaussian_phi(dist_surf, sigma_surf)
        A_coarse = gaussian_phi(dist_coarse, sigma_coarse)
        A_fine = gaussian_phi(dist_fine, sigma_fine)
        
        u_bottom = A_surf @ W_surf + A_coarse @ W_coarse + A_fine @ W_fine
        total_loss += (u_bottom ** 2).sum()
    
    return total_loss / N
# ============================================================================
# SAMPLING FUNCTIONS
# ============================================================================

def fps_numpy(P: np.ndarray, K: int) -> np.ndarray:
    """Farthest Point Sampling."""
    N = P.shape[0]
    if K >= N:
        return np.arange(N)
    sel = np.zeros(K, dtype=np.int64)
    sel[0] = np.random.randint(0, N)
    d2 = ((P - P[sel[0]]) ** 2).sum(axis=1)
    for k in range(1, K):
        idx = int(np.argmax(d2))
        sel[k] = idx
        d2 = np.minimum(d2, ((P - P[idx]) ** 2).sum(axis=1))
    return sel

def sample_volume_points(mesh: trimesh.Trimesh, N: int, rng: np.random.Generator,
                         max_tries: int = 50, overshoot: float = 1.5) -> np.ndarray:
    """Sample points inside mesh volume using rejection sampling."""
    if not mesh.is_watertight:
        raise ValueError("Mesh not watertight")
    
    bounds = mesh.bounds
    lo, hi = bounds[0], bounds[1]
    points = []
    tries = 0
    need = N
    
    while need > 0 and tries < max_tries:
        M = int(math.ceil(need * overshoot))
        cand = rng.uniform(lo, hi, size=(M, 3))
        mask = mesh.contains(cand)
        inside = cand[mask]
        if len(inside) > 0:
            points.append(inside)
            need -= inside.shape[0]
        tries += 1
    
    if len(points) == 0:
        return np.empty((0, 3))
    
    P = np.concatenate(points, axis=0)
    if P.shape[0] < N:
        print(f"[warn] Only sampled {P.shape[0]}/{N} interior points")
        return P
    
    #sel = fps_numpy(P, N)
    #return P[sel]
    return P[:N]

def near_surface_interior(mesh: trimesh.Trimesh, N: int, rng: np.random.Generator) -> np.ndarray:
    """Sample points near interior surface as fallback."""
    P, face_idx = trimesh.sample.sample_surface(mesh, N * 2)
    n = mesh.face_normals[face_idx]
    edges = mesh.edges_unique_length
    h = float(edges.mean()) if edges.size > 0 else float(mesh.scale) * 1e-2
    s = rng.uniform(0.05 * h, 0.5 * h, size=(P.shape[0], 1))
    Q = P - s * n
    
    try:
        mask = mesh.contains(Q)
        Q = Q[mask]
    except Exception:
        pass
    
    if Q.shape[0] >= N:
        sel = fps_numpy(Q, N)
        return Q[sel]
    return Q[:N] if Q.shape[0] > 0 else Q

# ============================================================================
# FIXED ADVANCED RBF SAMPLER AND SAMPLING FUNCTIONS
# ============================================================================


class AdvancedRBFSampler:
    """Advanced RBF sampling with memory-efficient local influence for large-scale problems."""
    
    def __init__(self, device='cpu', min_neighbors=5, r_multiplier=2.0, sigma=None,
                 local_influence_threshold=5e7, cutoff_threshold=0.1, 
                 require_point_coverage=True):
        self.device = device
        self.min_neighbors = min_neighbors
        self.r_multiplier = r_multiplier
        self.sigma = sigma
        self.local_influence_threshold = local_influence_threshold
        self.cutoff_threshold = cutoff_threshold
        self.require_point_coverage = require_point_coverage
        self.local_influence = False
        self.maxN = None
    
    def fps_naive(self, points: torch.Tensor, K: int) -> torch.Tensor:
        """Farthest point sampling (naive O(N·K) implementation)."""
        N, device = points.shape[0], points.device
        if K >= N:
            return torch.arange(N, device=device)
        
        indices = torch.zeros(K, dtype=torch.long, device=device)
        if K == 1:
            centroid = points.mean(dim=0, keepdim=True)
            indices[0] = torch.norm(points - centroid, dim=1).argmax()
            return indices
        
        dists = torch.full((N,), float("inf"), device=device)
        farthest = torch.randint(0, N, (1,), device=device).item()
        
        for i in range(K):
            indices[i] = farthest
            dist = torch.norm(points - points[farthest], dim=1)
            dists = torch.minimum(dists, dist)
            farthest = torch.argmax(dists).item()
            
        return indices
    
    def compute_activation_matrix_chunked(self, centers: torch.Tensor, sigmas: torch.Tensor, 
                                         vertices: torch.Tensor, row_block_size: int = 50000) -> torch.Tensor:
        """Build activation matrix in chunks to avoid GPU OOM."""
        num_centers, num_vertices = centers.shape[0], vertices.shape[0]
        activations = torch.empty(num_centers, num_vertices, device=vertices.device)
        
        for row_start in range(0, num_centers, row_block_size):
            row_end = min(row_start + row_block_size, num_centers)
            block_distances = torch.cdist(centers[row_start:row_end], vertices)
            block_sigmas = sigmas[row_start:row_end, None] if isinstance(sigmas, torch.Tensor) else sigmas
            
            # Gaussian kernel: exp(-d²/(2σ²))
            activations[row_start:row_end] = torch.exp(-(block_distances ** 2) / (2 * block_sigmas ** 2))
            
        torch.cuda.empty_cache()
        return activations
    
    def coverage_and_usefulness(self, acts: torch.Tensor, cutoff: float, min_neighbors: int):
        """Check vertex coverage and center usefulness."""
        above = acts > cutoff  # [R, V]
        coverage_per_vert = above.sum(dim=0)  # [V]
        uncovered_mask = coverage_per_vert < min_neighbors
        
        usefulness_per_center = above.sum(dim=1)  # [R]
        
        return uncovered_mask, usefulness_per_center, coverage_per_vert
    
    def cluster_uncovered(self, verts_bad: torch.Tensor, eps: float, min_samples: int):
        """DBSCAN clustering of uncovered vertices."""
        if verts_bad.shape[0] == 0:
            return []
        
        verts_np = verts_bad.cpu().numpy()
        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        labels = db.fit_predict(verts_np)
        
        clusters = []
        unique_labels = set(labels)
        for label in unique_labels:
            if label == -1:  # Noise points
                continue
            mask = labels == label
            cluster_pts = verts_bad[mask]
            clusters.append(cluster_pts)
        
        return clusters

    def sample_rbfs_from_mesh(self, mesh_verts: torch.Tensor, mesh_faces: torch.Tensor,
                             num_rbfs: int, sampling: str = "uniform",
                             overshoot: float = 3.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample RBF centers from mesh with memory-efficient processing.
        
        Args:
            mesh_verts: Vertex positions (N, 3)
            mesh_faces: Face indices (F, 3) [currently unused, for future curvature-based sampling]
            num_rbfs: Target number of RBF centers
            sampling: Sampling strategy ("uniform" or "curvature")
            overshoot: Oversample factor for initial candidates
            
        Returns:
            centers: RBF center positions (num_rbfs, 3)
            sigma: RBF widths (num_rbfs,)
        """
        device = mesh_verts.device
        N = num_rbfs
        n_candidates = int(math.ceil(N * overshoot))
        
        # Sample candidates
        if sampling == "uniform":
            # Simple FPS on all vertices
            indices = self.fps_naive(mesh_verts, n_candidates)
            candidates = mesh_verts[indices]
        else:
            # For now, fall back to uniform (can add curvature-based later)
            indices = self.fps_naive(mesh_verts, n_candidates)
            candidates = mesh_verts[indices]
        
        # Farthest-point subsample to exactly N centers
        centre_idx = self.fps_naive(candidates, K=N)
        centres = candidates[centre_idx]
        
        # Compute sigma based on k-nearest neighbors
        if self.sigma is None:
            sigma = auto_sigma(centres, k=max(self.min_neighbors, 1) + 1, r_multiplier=self.r_multiplier)
        else:
            sigma = self.sigma
        
        sigma_mean = sigma.mean().item()
        
        # Coverage refinement loop
        if self.require_point_coverage:
            print(f"[info] Starting coverage refinement (max_iters=30)...")
            
            for it in range(30):
                # Compute activation matrix in chunks
                acts = self.compute_activation_matrix_chunked(centres, sigma, mesh_verts)
                
                # Check coverage
                uncovered_mask, usefulness, coverage = self.coverage_and_usefulness(
                    acts, self.cutoff_threshold, self.min_neighbors
                )
                
                num_uncovered = uncovered_mask.sum().item()
                if num_uncovered == 0:
                    print(f"[info] Coverage achieved at iteration {it+1}")
                    break
                
                print(f"[iter {it+1}] Uncovered vertices: {num_uncovered}/{mesh_verts.shape[0]}")
                
                # Cluster uncovered vertices
                verts_uncovered = mesh_verts[uncovered_mask]
                clusters = self.cluster_uncovered(verts_uncovered, eps=sigma_mean * 0.5, min_samples=3)
                
                if len(clusters) == 0:
                    print(f"[info] No clusters found, stopping refinement")
                    break
                
                # Replace least useful centers with cluster centroids
                num_replace = min(len(clusters), centres.shape[0] // 10)  # Replace max 10% per iteration
                _, least_useful_idx = torch.topk(usefulness, k=num_replace, largest=False)
                
                for i, cluster in enumerate(clusters[:num_replace]):
                    new_center = cluster.mean(dim=0)
                    centres[least_useful_idx[i]] = new_center
                
                # Recompute sigma for new centers
                sigma = auto_sigma(centres, k=max(self.min_neighbors, 1) + 1, r_multiplier=self.r_multiplier)
                sigma_mean = sigma.mean().item()
                
                del acts
                torch.cuda.empty_cache()
            else:
                print(f"[warning] Max iterations reached, coverage incomplete")
        
        
        # Determine if local influence is needed
        verts_count = mesh_verts.shape[0]
        if (N * verts_count > self.local_influence_threshold):
            self.local_influence = True
            self.maxN = round(self.local_influence_threshold / verts_count)
            print(f"[info] Enabled local influence mode: maxN={self.maxN} (total centers={N}, vertices={verts_count})")
        else:
            self.maxN = N
            self.local_influence = False
        
        return centres, sigma
    
    def get_local_influence_indices(self, vertices: torch.Tensor, centers: torch.Tensor, 
                                   sigma: torch.Tensor) -> torch.Tensor:
        """
        Compute top-K most influential RBF centers for each vertex (memory-efficient chunked version).
        
        Args:
            vertices: Query points (V, 3)
            centers: RBF centers (R, 3)
            sigma: RBF widths (R,)
            
        Returns:
            idx: Top-K center indices for each vertex (V, K) where K = self.maxN
        """
        if not self.local_influence:
            return None
        
        device = vertices.device
        num_vertices = vertices.shape[0]
        cutoff = self.cutoff_threshold * 0.01
        
        # Determine chunk size based on available GPU memory
        if device.type == 'cuda':
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            # Estimate: each distance matrix element is ~4 bytes (float32)
            chunk_size = free_bytes // (centers.shape[0] * 4 * 4)  # Conservative factor
            chunk_size = min(max(chunk_size, 100), num_vertices)  # Clamp to reasonable range
        else:
            chunk_size = min(10000, num_vertices)
        
        # Process vertices in chunks
        all_idx = []
        all_acts = []
        
        for i in range(0, num_vertices, chunk_size):
            end_i = min(i + chunk_size, num_vertices)
            verts_chunk = vertices[i:end_i]
            
            # Compute distances and activations for this chunk
            dists = torch.cdist(verts_chunk.detach(), centers.detach())
            rbf_act_chunk = torch.exp(-(dists ** 2) / (2 * sigma.detach()[None, :] ** 2))
            
            # Sort to get top-K most influential centers
            rbf_act_sorted, idx_sorted = torch.sort(rbf_act_chunk, dim=1, descending=True)
            
            # Keep only top maxN
            rbf_act_top = rbf_act_sorted[:, :self.maxN]
            idx_top = idx_sorted[:, :self.maxN]
            
            all_acts.append(rbf_act_top.clone())
            all_idx.append(idx_top.clone())
            
            del dists, rbf_act_chunk, rbf_act_sorted, idx_sorted
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        
        # Concatenate all chunks
        rbf_act_all = torch.vstack(all_acts)
        idx_all = torch.vstack(all_idx)
        
        del all_acts, all_idx
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        
        # Refine maxN based on average influence
        valid_mask = rbf_act_all.mean(dim=0) > cutoff
        if valid_mask.any():
            refined_maxN = min(valid_mask.sum().item(), self.maxN)
        else:
            refined_maxN = self.maxN
        
        idx_final = idx_all[:, :refined_maxN].detach()
        
        print(f"[info] Local influence: refined maxN={refined_maxN} (original={self.maxN})")
        
        return idx_final
def sample_surface_rbfs_simple(mesh: trimesh.Trimesh, num_centers: int,
                               sampling: str = "uniform", 
                               r_multiplier: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple, fast surface RBF sampling - no coverage refinement needed.
    Surface quality is already good with FPS.
    
    Returns:
        centers_np: RBF center positions [num_centers, 3]
        sigma_np: RBF widths [num_centers,]
    """
    verts = mesh.vertices
    
    # Simple FPS on surface vertices
    if sampling == "uniform":
        indices = fps_numpy(verts, num_centers)
        centers_np = verts[indices]
    else:
        # Can add curvature-based sampling later
        indices = fps_numpy(verts, num_centers)
        centers_np = verts[indices]
    
    # Compute sigma on CPU
    centers = torch.from_numpy(centers_np).float()
    sigma = auto_sigma(centers, k=6, r_multiplier=r_multiplier)
    sigma_np = sigma.numpy()
    
    return centers_np, sigma_np


def sample_volume_rbfs_fast(mesh: trimesh.Trimesh, num_centers: int,
                            rng: np.random.Generator,
                            r_multiplier: float = 2.0,
                            max_tries: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast volume RBF sampling with uniform distribution.
    No FPS needed - rejection sampling already gives uniform distribution.
    
    Returns:
        centers_np: RBF center positions [num_centers, 3]
        sigma_np: RBF widths [num_centers,]
    """
    # Rejection sampling - already uniform
    if not mesh.is_watertight:
        raise ValueError("Mesh not watertight")
    
    bounds = mesh.bounds
    lo, hi = bounds[0], bounds[1]
    points = []
    tries = 0
    need = num_centers
    overshoot = 1.5
    
    while need > 0 and tries < max_tries:
        M = int(math.ceil(need * overshoot))
        cand = rng.uniform(lo, hi, size=(M, 3))
        # Chunked to avoid OOM
        mask = np.zeros(len(cand), dtype=bool)
        chunk_sz = 15000
        for ci in range(0, len(cand), chunk_sz):
            mask[ci:ci+chunk_sz] = mesh.contains(cand[ci:ci+chunk_sz])
        inside = cand[mask]
        if len(inside) > 0:
            points.append(inside)
            need -= inside.shape[0]
        tries += 1
    
    if len(points) == 0:
        # Fallback to near-surface sampling
        return near_surface_interior_simple(mesh, num_centers, rng, r_multiplier)
    
    P = np.concatenate(points, axis=0)
    if P.shape[0] < num_centers:
        print(f"[warn] Only sampled {P.shape[0]}/{num_centers} volume points")
        centers_np = P
    else:
        # No FPS - just take first N (already uniform random)
        centers_np = P[:num_centers]
    
    # Compute sigma
    centers = torch.from_numpy(centers_np).float()
    if centers.shape[0] > 1:
        sigma = auto_sigma(centers, k=min(6, centers.shape[0]-1), r_multiplier=r_multiplier)
    else:
        sigma = torch.ones(1) * r_multiplier
    sigma_np = sigma.numpy()
    
    return centers_np, sigma_np


def near_surface_interior_simple(mesh: trimesh.Trimesh, N: int, 
                                 rng: np.random.Generator,
                                 r_multiplier: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback: sample points near interior surface."""
    P, face_idx = trimesh.sample.sample_surface(mesh, N * 2)
    n = mesh.face_normals[face_idx]
    edges = mesh.edges_unique_length
    h = float(edges.mean()) if edges.size > 0 else float(mesh.scale) * 1e-2
    s = rng.uniform(0.05 * h, 0.5 * h, size=(P.shape[0], 1))
    Q = P - s * n
    
    try:
        mask = mesh.contains(Q)
        Q = Q[mask]
    except Exception:
        pass
    
    if Q.shape[0] >= N:
        centers_np = Q[:N]
    else:
        centers_np = Q
    
    # Compute sigma
    centers = torch.from_numpy(centers_np).float()
    if centers.shape[0] > 1:
        sigma = auto_sigma(centers, k=min(6, centers.shape[0]-1), r_multiplier=r_multiplier)
    else:
        sigma = torch.ones(1) * r_multiplier
    sigma_np = sigma.numpy()
    
    return centers_np, sigma_np

# ============================================================================
# HYBRID RBF FITTING WITH PHYSICS (NONLINEAR ONLY)
# ============================================================================

def fit_hybrid_rbf_physics(X_surf: torch.Tensor, u_surf: torch.Tensor,
                           C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                           sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                           X_interior: torch.Tensor, X_bottom: torch.Tensor,
                           n_iter: int, lr0: float, lrF: float,
                           alpha: float, beta: float, gamma: float, epsilon: float, delta: float,
                           mu: float, K_bulk: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit hybrid RBF with nonlinear physics constraints.
    
    Args:
        X_surf: Surface points [N_surf, 3]
        u_surf: Surface displacements [N_surf, 3]
        C_surf, C_coarse, C_fine: RBF centers
        sigma_surf, sigma_coarse, sigma_fine: RBF widths
        X_interior: Interior points for physics [N_int, 3]
        X_bottom: Bottom boundary points [N_bot, 3]
        n_iter: Number of iterations
        lr0, lrF: Initial and final learning rates
        alpha: Surface boundary weight
        beta: Regularization weight
        gamma: Incompressibility weight
        epsilon: Hyperelastic (Neo-Hookean) weight
        delta: Bottom boundary weight
        mu: Shear modulus
        K_bulk: Bulk modulus
    
    Returns:
        W_surf, W_coarse, W_fine: Optimized RBF weights
    """
    device = X_surf.device
    M_surf, M_coarse, M_fine = C_surf.shape[0], C_coarse.shape[0], C_fine.shape[0]
    
    print(f"[info] RBF centers: Surface={M_surf}, Coarse={M_coarse}, Fine={M_fine}")
    print(f"[info] Physics points: Interior={len(X_interior)}, Bottom={len(X_bottom)}")
    print(f"[info] Weights: alpha={alpha}, beta={beta}, gamma={gamma}, epsilon={epsilon}, delta={delta}")
    
    # Initialize weights
    W_surf = torch.empty(M_surf, 3, device=device, dtype=DTYPE)
    W_coarse = torch.empty(M_coarse, 3, device=device, dtype=DTYPE)
    W_fine = torch.empty(M_fine, 3, device=device, dtype=DTYPE)
    
    torch.nn.init.xavier_normal_(W_surf, gain=0.1)
    torch.nn.init.xavier_normal_(W_coarse, gain=0.01)
    torch.nn.init.xavier_normal_(W_fine, gain=0.01)
    
    W_surf.requires_grad_(True)
    W_coarse.requires_grad_(True)
    W_fine.requires_grad_(True)
    
    params = [W_surf, W_coarse, W_fine]
    optimizer = torch.optim.Adam(params, lr=lr0)
    decay_factor = (lrF / lr0) ** (1.0 / n_iter)
    
    # Pre-compute surface matrices
    dist_surf_surf = torch.cdist(X_surf, C_surf)
    dist_surf_coarse = torch.cdist(X_surf, C_coarse)
    dist_surf_fine = torch.cdist(X_surf, C_fine)
    
    A_surf_surf = gaussian_phi(dist_surf_surf, sigma_surf)
    A_surf_coarse = gaussian_phi(dist_surf_coarse, sigma_coarse)
    A_surf_fine = gaussian_phi(dist_surf_fine, sigma_fine)
    
    # Scaling for boundary loss
    u_scale = torch.std(u_surf, dim=0).clamp(min=1e-6)
    
    # Auto-scaling based on iteration 2 values
    scale_hyperelastic = None
    scale_incomp = None
    
    # Loss tracking for overfitting analysis
    loss_history = []
    boundary_loss_history = []
    physics_loss_history = []
    
    print(f"[info] Starting optimization for {n_iter} iterations...")
    
    for it in range(n_iter):
        optimizer.zero_grad()
        
        # 1. Surface boundary loss
        u_pred = A_surf_surf @ W_surf + A_surf_coarse @ W_coarse + A_surf_fine @ W_fine
        residual = (u_pred - u_surf) / u_scale[None, :]
        loss_boundary = alpha * (residual ** 2).mean()
        
        # 2. Bottom boundary loss
        loss_bottom = 0.0
        if delta > 0 and len(X_bottom) > 0:
            loss_bottom = delta * bottom_boundary_constraint(
                X_bottom, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
                W_surf, W_coarse, W_fine)
        
        # 3. Physics losses (nonlinear only)
        loss_hyperelastic = 0.0
        loss_incomp = 0.0
        
        if len(X_interior) > 0:
            # Neo-Hookean hyperelastic
            if epsilon > 0:
                raw_hyperelastic = neo_hookean_constraint(
                    X_interior, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
                    W_surf, W_coarse, W_fine, mu=mu, K=K_bulk)
                
                # Auto-scale at iteration 2
                if it == 2 and scale_hyperelastic is None:
                    scale_hyperelastic = raw_hyperelastic.detach() + 1e-8
                    #print(f"[info] Hyperelastic scale: {scale_hyperelastic.item():.6e}")
                
                if scale_hyperelastic is not None:
                    loss_hyperelastic = epsilon * (raw_hyperelastic / scale_hyperelastic)
                else:
                    loss_hyperelastic = epsilon * raw_hyperelastic
            
            # Incompressibility
            if gamma > 0:
                raw_incomp = incompressibility_constraint(
                    X_interior, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
                    W_surf, W_coarse, W_fine)
                
                # Auto-scale at iteration 2
                if it == 2 and scale_incomp is None:
                    scale_incomp = raw_incomp.detach() + 1e-8
                    #print(f"[info] Incompressibility scale: {scale_incomp.item():.6e}")
                
                if scale_incomp is not None:
                    loss_incomp = gamma * (raw_incomp / scale_incomp)
                else:
                    loss_incomp = gamma * raw_incomp
        
        # 4. Regularization
        loss_reg = beta * ((W_surf ** 2).mean() + (W_coarse ** 2).mean() + (W_fine ** 2).mean())
        
        # Total loss
        loss = loss_boundary + loss_bottom + loss_hyperelastic + loss_incomp + loss_reg
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        
        # Update learning rate
        new_lr = lr0 * (decay_factor ** (it + 1))
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
        
        # Track losses for overfitting analysis
        loss_history.append(loss.item())
        boundary_loss_history.append(loss_boundary.item())
        physics_total = (loss_hyperelastic.item() if isinstance(loss_hyperelastic, torch.Tensor) else 0) +                        (loss_incomp.item() if isinstance(loss_incomp, torch.Tensor) else 0)
        physics_loss_history.append(physics_total)
        
        # Progress
        if it % 100 == 0:
            boundary_error = torch.norm(u_pred - u_surf, dim=1).mean().item()
            print(f"Iter {it}: loss={loss.item():.6f} "
                  f"(boundary={boundary_error:.8f}mm, "
                  f"bottom={loss_bottom.item() if isinstance(loss_bottom, torch.Tensor) else 0:.6f}, "
                  f"hyperelastic={loss_hyperelastic.item() if isinstance(loss_hyperelastic, torch.Tensor) else 0:.6f}, "
                  f"incomp={loss_incomp.item() if isinstance(loss_incomp, torch.Tensor) else 0:.6f})")
    
    return W_surf.detach(), W_coarse.detach(), W_fine.detach(), loss_history, boundary_loss_history, physics_loss_history

# ============================================================================
# MAIN FUNCTION
# ============================================================================

# ============================================================================
# EVALUATION FUNCTIONS FOR NONLINEAR PHYSICS
# ============================================================================

def evaluate_hybrid_deformation_and_strain(P: torch.Tensor, 
                                          C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                                          sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                                          W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                                          green: bool = True, block: int = 50000) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate hybrid RBF deformation and strain for nonlinear physics.
    """
    device = P.device
    N = P.shape[0]
    ux = torch.empty((N, 3), dtype=DTYPE, device=device)
    vm = torch.empty((N,), dtype=DTYPE, device=device)
    B = block
    I3 = torch.eye(3, dtype=DTYPE, device=device)
    
    for s in range(0, N, B):
        e = min(N, s + B)
        Pb = P[s:e]
        
        # Compute displacement from all three RBF layers
        dist_surf = torch.cdist(Pb, C_surf)
        dist_coarse = torch.cdist(Pb, C_coarse)
        dist_fine = torch.cdist(Pb, C_fine)
        
        A_surf = gaussian_phi(dist_surf, sigma_surf)
        A_coarse = gaussian_phi(dist_coarse, sigma_coarse)
        A_fine = gaussian_phi(dist_fine, sigma_fine)
        
        u_total = A_surf @ W_surf + A_coarse @ W_coarse + A_fine @ W_fine
        ux[s:e] = u_total
        
        # Compute strain using gradients
        grad_phi_surf = gaussian_grad_phi(Pb, C_surf, sigma_surf)
        grad_phi_coarse = gaussian_grad_phi(Pb, C_coarse, sigma_coarse)
        grad_phi_fine = gaussian_grad_phi(Pb, C_fine, sigma_fine)
        
        grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
        grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
        grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
        grad_u = grad_u_surf + grad_u_coarse + grad_u_fine
        
        if green:
            # Green strain: E = 0.5 * (∇u + ∇u^T + ∇u^T ∇u)
            F = I3[None, :, :] + grad_u
            C = torch.einsum('nij,nkj->nik', F, F)
            E = 0.5 * (C - I3[None, :, :])
        else:
            # Linear strain: ε = 0.5 * (∇u + ∇u^T)
            E = 0.5 * (grad_u + grad_u.transpose(1, 2))
        
        # Von Mises strain
        dev_E = E - (torch.einsum('nii->n', E) / 3.0)[:, None, None] * I3[None, :, :]
        vm[s:e] = torch.sqrt((2.0/3.0) * torch.einsum('nij,nij->n', dev_E, dev_E))
    
    return ux, vm

def evaluate_hybrid_deformation_and_strain_local(P: torch.Tensor, 
                                               C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                                               sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                                               W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                                               sampler=None, green: bool = True, block: int = 50000) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Wrapper that calls the regular evaluation function (local influence not implemented for nonlinear).
    """
    return evaluate_hybrid_deformation_and_strain(
        P, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
        W_surf, W_coarse, W_fine, green=green, block=block)

def csv_to_vtp_direct(data_dict, output_file):
    """
    Convert dictionary data to VTP format directly
    Uses Points:0, Points:1, Points:2 as XYZ coordinates
    Other keys are used as point data features
    """
    print(f"Converting data to VTP format: {output_file}")
    
    # Extract coordinates
    points = np.column_stack([
        data_dict['Points:0'],
        data_dict['Points:1'], 
        data_dict['Points:2']
    ]).astype(np.float64)
    
    print(f"Points shape: {points.shape}")
    
    # Create VTK points
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points))
    
    # Create polydata
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_points)
    
    # Create vertices for point cloud
    vertices = vtk.vtkCellArray()
    for i in range(len(points)):
        vertices.InsertNextCell(1, [i])
    polydata.SetVerts(vertices)
    
    # Add feature data (all keys except Points coordinates)
    coord_keys = ['Points:0', 'Points:1', 'Points:2']
    feature_keys = [key for key in data_dict.keys() if key not in coord_keys]
    
    for key in feature_keys:
        # Convert to numpy array and ensure float64
        if isinstance(data_dict[key], (list, np.ndarray)):
            data = np.array(data_dict[key]).astype(np.float64)
        else:
            data = np.array([data_dict[key]]).astype(np.float64)
        
        # Create VTK array
        vtk_array = numpy_to_vtk(data)
        vtk_array.SetName(key)
        
        # Add to point data
        polydata.GetPointData().AddArray(vtk_array)
    
    # Write VTP file
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(output_file)
    writer.SetInputData(polydata)
    writer.Write()
    
    print(f"Successfully wrote VTP file: {output_file}")
    #print(f"Number of points: {polydata.GetNumberOfPoints()}")
    #print(f"Number of point data arrays: {polydata.GetPointData().GetNumberOfArrays()}")

# ============================================================================
# MAIN FUNCTION WITH NONLINEAR PHYSICS
# ============================================================================

def main():
    """Main execution with hybrid surface + volume RBFs and nonlinear physics constraints."""
    
    class Args:
        # Input/Output
        ref = "cube_100k_5000N/unformed_cube_STL_100k.stl"
        defo = "cube_100k_5000N/deformed_cube_from_csv_100k.stl"
        out = "rbf_hybrid_physics_100k_5000N_hookean_uniform_memory_efficient_r_3"
        
        # Surface RBF parameters
        surf_centres = 3000
        surf_sampling = "uniform"  # "uniform" or "curvature"
        surf_overshoot = 3.0       # Oversampling factor for advanced sampling
        
        # Two-layer volume RBF parameters
        vol_centres_coarse = 10000
        vol_centres_fine = 25000
        
        # RBF parameters
        sigma = "auto"
        r_multiplier_surf = 1.5
        r_multiplier_coarse = 1.5
        r_multiplier_fine = 1.0
        
        # Nonlinear physics parameters
        E = 1.647e9        # Young's modulus (Pa)
        nu = 0.4078        # Poisson's ratio
        rho = 1178.0       # Density (kg/m³)
        applied_force = 5000.0  # Applied force (N)
        
        # Optimization parameters - NONLINEAR WEIGHTS
        alpha = 1000.0     # Surface RBF weight (very strong for precise surface fitting)
        beta = 1e-6       # Regularization weight
        gamma = 100.0      # Incompressibility constraint weight 
        epsilon = 100.0    # Neo-Hookean hyperelastic constraint weight
        delta = 1000.0     # Bottom boundary constraint weight (strong)
        green = True      # Use Green strain
        
        # Training parameters
        n_iter_vol = 10000
        lr0 = 5e-4
        lrF = 1e-6
        
        # System parameters
        device = "cuda"
        nvol = 10000
        seed = 234
        use_ground_truth_surface = True

    args = Args()
    
    # Setup
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"[info] Device: {device}")
    print(f"[info] Hybrid Surface + Volume RBF with NONLINEAR Physics")
    print(f"[info] Material Properties: E={args.E:.2e} Pa, ν={args.nu}, ρ={args.rho} kg/m³")
    print(f"[info] Loading: {args.applied_force} N uniform compression")
    
    # Convert material properties for Neo-Hookean model
    mu = args.E / (2.0 * (1.0 + args.nu))  # Shear modulus
    K_bulk = args.E / (3.0 * (1.0 - 2.0 * args.nu))  # Bulk modulus
    print(f"[info] Nonlinear parameters: μ={mu:.2e} Pa, K={K_bulk:.2e} Pa")
    
    # Load meshes
    print('\n[info] Loading meshes...')
    mesh_ref: trimesh.Trimesh = trimesh.load(args.ref, force='mesh')
    mesh_def: trimesh.Trimesh = trimesh.load(args.defo, force='mesh')
    
    # Convert from meters to millimeters - UPDATE THE MESH OBJECTS TOO
    mesh_ref.vertices = mesh_ref.vertices * 1000.0
    mesh_def.vertices = mesh_def.vertices * 1000.0

    Vref = np.asarray(mesh_ref.vertices)  # Remove *1000 here since already converted
    Vdef = np.asarray(mesh_def.vertices) 
    
    # Align meshes
    ref_y_min = Vref[:, 1].min()
    def_y_min = Vdef[:, 1].min()
    y_offset = ref_y_min - def_y_min
    Vdef[:, 1] += y_offset
    mesh_def.vertices = Vdef
    
    # Compute displacement field
    D_np = Vdef - Vref
    displacement_mag = np.linalg.norm(D_np, axis=1)
    print(f"Displacement range: {displacement_mag.min():.3f} to {displacement_mag.max():.3f} mm")
    
    rng = np.random.default_rng(args.seed)
    
    # Surface boundary conditions
    print('\n=== Ground Truth Surface Boundary Conditions ===')
    X_surf = to_torch(Vref, device)
    u_surf = to_torch(D_np, device)
    u_surf_np = D_np
    print(f"[info] Using {len(Vref)} ground truth boundary conditions")
    
    # ------------------------------------------------------------------------
    # SURFACE RBF SAMPLING
    # ------------------------------------------------------------------------
    print('\n=== Hybrid Surface + Volume RBF Setup ===')
    print(f"[info] Sampling {args.surf_centres} surface centers using {args.surf_sampling} method...")
    
    C_surf_np, sigma_surf_np = sample_surface_rbfs_simple(
        mesh_ref, 
        args.surf_centres,
        sampling=args.surf_sampling,
        r_multiplier=args.r_multiplier_surf
    )
    print(f"[info] Surface RBF sampling completed: {len(C_surf_np)} centers")
    surf_sampler = None
    
    # ------------------------------------------------------------------------
    # VOLUME RBF SAMPLING
    # ------------------------------------------------------------------------
    print(f"[info] Sampling {args.vol_centres_coarse} coarse + {args.vol_centres_fine} fine volume centers...")
    
    cp = get_cache(args.ref, args.vol_centres_coarse, args.r_multiplier_coarse, args.seed, 'c')
    if os.path.exists(cp):
        C_coarse_np, sigma_coarse_np = load_cache(cp)
    else:
        C_coarse_np, sigma_coarse_np = sample_volume_rbfs_fast(
            mesh_ref, 
            args.vol_centres_coarse, 
            rng,
            r_multiplier=args.r_multiplier_coarse
        )
        save_cache(cp, C_coarse_np, sigma_coarse_np)
    print(f"[info] Coarse volume RBF sampling completed: {len(C_coarse_np)} centers")
    
    fp = get_cache(args.ref, args.vol_centres_fine, args.r_multiplier_fine, args.seed, 'f')
    if os.path.exists(fp):
        C_fine_np, sigma_fine_np = load_cache(fp)
    else:
        C_fine_np, sigma_fine_np = sample_volume_rbfs_fast(
            mesh_ref,
            args.vol_centres_fine,
            rng, 
            r_multiplier=args.r_multiplier_fine
        )
        save_cache(fp, C_fine_np, sigma_fine_np)
    print(f"[info] Fine volume RBF sampling completed: {len(C_fine_np)} centers")
    
    # ------------------------------------------------------------------------
    # TRANSFER TO GPU
    # ------------------------------------------------------------------------
    C_surf = to_torch(C_surf_np, device)
    C_coarse = to_torch(C_coarse_np, device)
    C_fine = to_torch(C_fine_np, device)
    
    sigma_surf = to_torch(sigma_surf_np, device)
    sigma_coarse = to_torch(sigma_coarse_np, device)
    sigma_fine = to_torch(sigma_fine_np, device)
    
    print(f"[info] Surface RBF widths: {sigma_surf.mean().item():.3f} ± {sigma_surf.std().item():.3f} mm")
    print(f"[info] Coarse RBF widths: {sigma_coarse.mean().item():.3f} ± {sigma_coarse.std().item():.3f} mm")
    print(f"[info] Fine RBF widths: {sigma_fine.mean().item():.3f} ± {sigma_fine.std().item():.3f} mm")    
    


    # === VISUALIZATION: Surface RBF Centers ===
    print('\n=== Visualizing Surface RBF Centers ===')
    
    # Load deformed mesh for visualization
    mesh_def_vis = trimesh.load(args.defo, force='mesh')
    mesh_def_vis.vertices = mesh_def_vis.vertices * 1000.0  # Convert to mm
    
    # Align deformed mesh
    def_y_min_vis = mesh_def_vis.vertices[:, 1].min()
    y_offset_vis = ref_y_min - def_y_min_vis
    mesh_def_vis.vertices[:, 1] += y_offset_vis
    
    # Sample mesh surface for visualization
    mesh_surface_sample = mesh_def_vis.sample(8000)
    
    # Create surface RBF visualization
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(mesh_surface_sample[:, 0], mesh_surface_sample[:, 1], mesh_surface_sample[:, 2], 
               c='lightblue', alpha=0.4, s=1, label='Deformed Mesh Surface')
    ax.scatter(C_surf_np[:, 0], C_surf_np[:, 1], C_surf_np[:, 2], 
               c='red', s=12, alpha=0.8, label=f'Surface RBF Centers ({args.surf_centres})')
    
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('Surface RBF Centers on Deformed Mesh')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'surface_rbf_centers.png'), dpi=150, bbox_inches='tight')
    #plt.show()
    print(f'[info] Surface RBF centers visualization saved to: {os.path.join(args.out, "surface_rbf_centers.png")}')

    # Sample volume RBF centers
    print(f"[info] Sampling {args.vol_centres_coarse} coarse + {args.vol_centres_fine} fine centers...")
    # try:
    #     C_coarse_np = sample_volume_points(mesh_ref, args.vol_centres_coarse, rng)
    #     C_fine_np = sample_volume_points(mesh_ref, args.vol_centres_fine, rng)
    # except Exception:
    #     C_coarse_np = near_surface_interior(mesh_ref, args.vol_centres_coarse, rng)
    #     C_fine_np = near_surface_interior(mesh_ref, args.vol_centres_fine, rng)
    
    # C_coarse = to_torch(C_coarse_np, device)
    # C_fine = to_torch(C_fine_np, device)

    # === VISUALIZATION: Volume RBF Centers ===
    print('\n=== Visualizing Volume RBF Centers ===')
    
    # Create volume RBF visualization
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Use the same mesh surface sample as before
    ax.scatter(mesh_surface_sample[:, 0], mesh_surface_sample[:, 1], mesh_surface_sample[:, 2], 
               c='lightblue', alpha=0.3, s=1, label='Deformed Mesh Surface')
    ax.scatter(C_coarse_np[:, 0], C_coarse_np[:, 1], C_coarse_np[:, 2], 
               c='green', s=10, alpha=0.7, label=f'Coarse Volume Centers ({args.vol_centres_coarse})')
    ax.scatter(C_fine_np[:, 0], C_fine_np[:, 1], C_fine_np[:, 2], 
               c='orange', s=6, alpha=0.6, label=f'Fine Volume Centers ({args.vol_centres_fine})')
    
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('Volume RBF Centers Inside Deformed Mesh')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'volume_rbf_centers.png'), dpi=150, bbox_inches='tight')
    #plt.show()
    print(f'[info] Volume RBF centers visualization saved to: {os.path.join(args.out, "volume_rbf_centers.png")}')
    
    # Sample interior and bottom boundary points for physics constraints
    print('\n=== Physics Constraint Points ===')
    try:
        X_interior_np, _ = sample_volume_rbfs_fast(mesh_ref, 5000, rng, r_multiplier=2.0)
    except Exception:
        X_interior_np = near_surface_interior(mesh_ref, 5000, rng)
    
    X_interior = to_torch(X_interior_np, device)
    
    # Bottom boundary points (Y = Y_min)
    y_tolerance = 0.1  # mm
    bottom_mask = np.abs(Vref[:, 1] - ref_y_min) < y_tolerance
    X_bottom_np = Vref[bottom_mask]
    X_bottom = to_torch(X_bottom_np, device)
    
    print(f"[info] Interior points: {len(X_interior)}")
    print(f"[info] Bottom boundary points: {len(X_bottom)}")
    
    # Fit hybrid surface + volume RBF with nonlinear physics
    print('\n=== Nonlinear Physics Training ===')
    W_surf, W_coarse, W_fine, loss_hist, boundary_hist, physics_hist = fit_hybrid_rbf_physics(
        X_surf, u_surf, C_surf, C_coarse, C_fine, 
        sigma_surf, sigma_coarse, sigma_fine, 
        X_interior, X_bottom,
        n_iter=args.n_iter_vol, lr0=args.lr0, lrF=args.lrF,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma, 
        epsilon=args.epsilon, delta=args.delta,
        mu=mu, K_bulk=K_bulk)
    
    # Save and plot loss history
    print('\n=== Loss History Analysis ===')
    
    loss_data = {
        'iteration': list(range(len(loss_hist))),
        'total_loss': loss_hist,
        'boundary_loss': boundary_hist,
        'physics_loss': physics_hist
    }
    
    # Save to CSV
    loss_df = pd.DataFrame(loss_data)
    loss_csv = os.path.join(args.out, 'loss_history.csv')
    loss_df.to_csv(loss_csv, index=False)
    print(f"[info] Loss history saved to: {loss_csv}")
    
    # Plot loss curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Total loss
    axes[0, 0].plot(loss_hist, 'b-', linewidth=0.5)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Total Loss (log scale)')
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Boundary loss
    axes[0, 1].plot(boundary_hist, 'g-', linewidth=0.5)
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Boundary Loss')
    axes[0, 1].set_title('Boundary Loss (Surface Fitting)')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Physics loss
    axes[1, 0].plot(physics_hist, 'r-', linewidth=0.5)
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Physics Loss')
    axes[1, 0].set_title('Physics Loss (Hyperelastic + Incompressibility)')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Last 20% to check overfitting
    start_idx = int(len(loss_hist) * 0.8)
    axes[1, 1].plot(range(start_idx, len(loss_hist)), loss_hist[start_idx:], 'b-', label='Total', linewidth=1)
    axes[1, 1].plot(range(start_idx, len(boundary_hist)), boundary_hist[start_idx:], 'g-', label='Boundary', linewidth=1)
    axes[1, 1].plot(range(start_idx, len(physics_hist)), physics_hist[start_idx:], 'r-', label='Physics', linewidth=1)
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Last 20% - Overfitting Check')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    loss_plot = os.path.join(args.out, 'loss_curves.png')
    plt.savefig(loss_plot, dpi=150, bbox_inches='tight')
    print(f"[info] Loss curves saved to: {loss_plot}")
    
    # Check for overfitting
    final_10pct = int(len(boundary_hist) * 0.9)
    boundary_trend = boundary_hist[final_10pct:]
    if len(boundary_trend) > 100:
        early = np.mean(boundary_trend[:50])
        late = np.mean(boundary_trend[-50:])
        if late > early * 1.1:
            print(f"⚠ WARNING: Boundary loss increasing in final iterations ({early:.6f} → {late:.6f})")
            print(f"   This suggests overfitting - consider reducing iterations or increasing regularization")
        else:
            print(f"✓ No overfitting detected - boundary loss stable/decreasing ({early:.6f} → {late:.6f})")
    
    # Evaluation
    print('\n=== Volume Evaluation ===')
    print(f'[info] Evaluating deformation at {args.nvol} points...')
    try:
        P_np, _ = sample_volume_rbfs_fast(mesh_ref, args.nvol, rng, r_multiplier=2.0)
    except Exception:
        P_np = near_surface_interior(mesh_ref, args.nvol, rng)
    
    P = to_torch(P_np, device)
    
    # Evaluate deformation and strain
    u_vol, vm_vol = evaluate_hybrid_deformation_and_strain_local(
    P, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine, 
    W_surf, W_coarse, W_fine, sampler=surf_sampler, green=args.green)
    
    P_def_np = P_np + u_vol.detach().cpu().numpy()
    u_vol_np = u_vol.detach().cpu().numpy()
    vm_vol_np = vm_vol.detach().cpu().numpy()
    
    print(f"Displacement range: {u_vol_np.min():.6f} to {u_vol_np.max():.6f} mm")
    print(f"Strain range: {vm_vol_np.min():.6f} to {vm_vol_np.max():.6f}")
    
    # ADD DEFORMATION AND STRAIN STATISTICS
    displacement_magnitude = np.linalg.norm(u_vol_np, axis=1)
    print(f"\n=== Deformation Statistics ===")
    print(f"Displacement magnitude - Mean: {displacement_magnitude.mean():.6f} mm, Max: {displacement_magnitude.max():.6f} mm")

    print(f"\n=== Strain Statistics ===")
    print(f"Von Mises strain - Mean: {vm_vol_np.mean():.6f}, Max: {vm_vol_np.max():.6f}")
    
    # Save results
    print('\n=== Saving Results ===')
    
    # Surface results (with hybrid prediction)
    with torch.no_grad():
        dist_surf_surf = torch.cdist(X_surf, C_surf)
        dist_surf_coarse = torch.cdist(X_surf, C_coarse)
        dist_surf_fine = torch.cdist(X_surf, C_fine)
        
        A_surf_surf = gaussian_phi(dist_surf_surf, sigma_surf)
        A_surf_coarse = gaussian_phi(dist_surf_coarse, sigma_coarse)
        A_surf_fine = gaussian_phi(dist_surf_fine, sigma_fine)
        
        u_surf_hybrid = (A_surf_surf @ W_surf + A_surf_coarse @ W_coarse + A_surf_fine @ W_fine).cpu().numpy()
    
    Vdef_surf = Vref + u_surf_hybrid
    surface_data = {
        "Points:0": Vdef_surf[:, 0], "Points:1": Vdef_surf[:, 1], "Points:2": Vdef_surf[:, 2],
        "original_x": Vref[:, 0], "original_y": Vref[:, 1], "original_z": Vref[:, 2],
        "displacement_x": u_surf_hybrid[:, 0], "displacement_y": u_surf_hybrid[:, 1], "displacement_z": u_surf_hybrid[:, 2],
        "displacement_magnitude": np.linalg.norm(u_surf_hybrid, axis=1),
        "ground_truth_x": u_surf_np[:, 0], "ground_truth_y": u_surf_np[:, 1], "ground_truth_z": u_surf_np[:, 2]
    }
    pd.DataFrame(surface_data).to_csv(os.path.join(args.out, "surface_results.csv"), index=False)
    csv_to_vtp_direct(surface_data, os.path.join(args.out, "surface_results.vtp"))
    
    # Volume results
    volume_data = {
        "Points:0": P_def_np[:, 0], "Points:1": P_def_np[:, 1], "Points:2": P_def_np[:, 2],
        "original_x": P_np[:, 0], "original_y": P_np[:, 1], "original_z": P_np[:, 2],
        "strain": vm_vol_np,
        "displacement_x": u_vol_np[:, 0], "displacement_y": u_vol_np[:, 1], "displacement_z": u_vol_np[:, 2],
        "displacement_magnitude": np.linalg.norm(u_vol_np, axis=1)
    }
    df_volume = pd.DataFrame(volume_data)
    df_volume.to_csv(os.path.join(args.out, "volume_results.csv"), index=False)
    df_volume.to_csv(os.path.join(args.out, "strain_volume.csv"), index=False)
    csv_to_vtp_direct(volume_data, os.path.join(args.out, "volume_results.vtp"))
    csv_to_vtp_direct(volume_data, os.path.join(args.out, "strain_volume.vtp"))
    
    # Cross-section analysis (Z=10mm)
    # print('\n=== Z=10mm Cross-Section Analysis ===')
    # x_min, x_max = Vref[:, 0].min(), Vref[:, 0].max()
    # y_min, y_max = Vref[:, 1].min(), Vref[:, 1].max()
    
    # n_grid = 70
    # x_grid = np.linspace(x_min, x_max, n_grid)
    # y_grid = np.linspace(y_min, y_max, n_grid)
    # X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
    # Z_grid = np.full_like(X_grid, 10.0)
    
    # grid_points = np.stack([X_grid.flatten(), Y_grid.flatten(), Z_grid.flatten()], axis=1)
    
    # try:
    #     inside_mask = mesh_ref.contains(grid_points)
    #     grid_points_inside = grid_points[inside_mask]
    #     print(f"[info] {len(grid_points_inside)}/{len(grid_points)} grid points inside mesh")
    # except:
    #     grid_points_inside = grid_points
    #     inside_mask = np.ones(len(grid_points), dtype=bool)
    
    # if len(grid_points_inside) > 0:
    #     P_grid = to_torch(grid_points_inside, device)
    #     u_grid, vm_grid = evaluate_hybrid_deformation_and_strain(
    #         P_grid, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine, 
    #         W_surf, W_coarse, W_fine, green=args.green, block=10000)
        
    #     u_grid_np = u_grid.detach().cpu().numpy()
    #     vm_grid_np = vm_grid.detach().cpu().numpy()
    #     P_grid_def_np = grid_points_inside + u_grid_np
        
    #     # Create full arrays
    #     n_total = len(grid_points)
    #     u_full = np.full((n_total, 3), np.nan)
    #     vm_full = np.full(n_total, np.nan)
    #     P_def_full = np.full((n_total, 3), np.nan)
        
    #     u_full[inside_mask] = u_grid_np
    #     vm_full[inside_mask] = vm_grid_np
    #     P_def_full[inside_mask] = P_grid_def_np
        
    #     cross_section_data = {
    #         "Points:0": P_def_full[:, 0],
    #         "Points:1": P_def_full[:, 1], 
    #         "Points:2": P_def_full[:, 2],
    #         "strain": vm_full,
    #         "displacement_magnitude": np.linalg.norm(u_full, axis=1),
    #         "X_Orig": grid_points[:, 0],
    #         "Y_Orig": grid_points[:, 1], 
    #         "Z_Orig": grid_points[:, 2],
    #         "displacement_x": u_full[:, 0],
    #         "displacement_y": u_full[:, 1],
    #         "displacement_z": u_full[:, 2],
    #         "grid_i": np.repeat(np.arange(n_grid), n_grid),
    #         "grid_j": np.tile(np.arange(n_grid), n_grid),
    #         "inside_mesh": inside_mask
    #     }
        
    #     pd.DataFrame(cross_section_data).to_csv(
    #         os.path.join(args.out, "cross_section_z10_uniform.csv"), index=False)
        
    #     print(f"[info] Saved cross-section with {np.sum(inside_mask)} interior points")
    
    # print(f'\n[done] NONLINEAR PHYSICS - Hybrid Surface + Volume RBF deformation analysis complete!')
    # print(f'[info] Results saved to: {args.out}/')

    # === Ground Truth Validation ===
    print('\n=== Ground Truth Validation (Nonlinear Physics) ===')

    csv_path = '/mnt/c/Users/User/Documents/strain_field_reconstruction/cube_100k_5000N/merged_ansys_data_100k.csv'
    if os.path.exists(csv_path):
        df_gt = pd.read_csv(csv_path)
        
        # Convert coordinates from meters to millimeters
        print('[info] Converting coordinates from meters to millimeters...')
        deformed_coords_m = df_gt[['DEFX', 'DEFY', 'DEFZ']].values  # In meters
        deformed_coords_mm = deformed_coords_m * 1000.0  # Convert to mm
        
        P_gt = to_torch(deformed_coords_mm, device)
        
        # Convert ground truth deformation from meters to millimeters
        gt_deformation_m = df_gt['Deformation'].values  # In meters
        gt_deformation_mm = gt_deformation_m * 1000.0  # Convert to mm
        
        # Ground truth strain (already dimensionless)
        gt_strain = df_gt['Strain'].values
        
        print(f'[info] Ground truth deformation range: {gt_deformation_mm.min():.6f} - {gt_deformation_mm.max():.6f} mm')
        print(f'[info] Ground truth strain range: {gt_strain.min():.6f} - {gt_strain.max():.6f}')
        
        # Evaluate RBF at ground truth points (now in mm)
        u_pred, strain_pred = evaluate_hybrid_deformation_and_strain(
             P_gt, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine, 
            W_surf, W_coarse, W_fine, green=args.green, block=10000)
        
        # Compute predicted deformation magnitude (RBF output is in mm)
        pred_deformation_mm = np.linalg.norm(u_pred.detach().cpu().numpy(), axis=1)
        pred_strain = strain_pred.detach().cpu().numpy()
        
        # Deformation errors
        deformation_absolute_error_mm = np.abs(pred_deformation_mm - gt_deformation_mm)
        
        # Strain errors (absolute values)
        strain_absolute_error = np.abs(pred_strain - gt_strain)
        
        print(f'[info] Nonlinear Physics - Predicted deformation range: {pred_deformation_mm.min():.6f} - {pred_deformation_mm.max():.6f} mm')
        print(f'[info] Nonlinear Physics - Predicted strain range: {pred_strain.min():.6f} - {pred_strain.max():.6f}')
        
        # Add to dataframe and save
        df_gt['Nonlinear_Predicted_Deformation_mm'] = pred_deformation_mm
        df_gt['Ground_Truth_Deformation_mm'] = gt_deformation_mm
        df_gt['Nonlinear_Deformation_Absolute_Error_mm'] = deformation_absolute_error_mm

        # Calculate relative error percentage for deformation (optional - more meaningful than absolute)
        deformation_relative_error_percent = np.where(
            np.abs(gt_deformation_mm) > 1e-9,  # Avoid division by very small numbers
            (deformation_absolute_error_mm / np.abs(gt_deformation_mm)) * 100.0,
            0.0
        )
        df_gt['Nonlinear_Deformation_Relative_Error_percent'] = deformation_relative_error_percent

        df_gt['Nonlinear_Predicted_Strain'] = pred_strain
        df_gt['Ground_Truth_Strain'] = gt_strain
        df_gt['Nonlinear_Strain_Absolute_Error'] = strain_absolute_error

        # CORRECTED: Calculate relative error percentage for strain
        strain_relative_error_percent = np.where(
            np.abs(gt_strain) > 1e-12,  # Avoid division by very small numbers
            (strain_absolute_error / np.abs(gt_strain)) * 100.0,
            0.0
        )
        df_gt['Nonlinear_Strain_Relative_Error_percent'] = strain_relative_error_percent
        

        # Save CSV
        df_gt.to_csv(os.path.join(args.out, 'enhanced_ground_truth_validation_complete.csv'), index=False)
        
        # Convert to VTP format with DEFX, DEFY, DEFZ as coordinates
        gt_vtp_data = {
            "Points:0": df_gt['DEFX'].values * 1000.0,  # Convert to mm if needed
            "Points:1": df_gt['DEFY'].values * 1000.0,  # Convert to mm if needed  
            "Points:2": df_gt['DEFZ'].values * 1000.0,  # Convert to mm if needed
        }
        
        # Add all other columns as features
        feature_cols = [col for col in df_gt.columns if col not in ['DEFX', 'DEFY', 'DEFZ']]
        for col in feature_cols:
            gt_vtp_data[col] = df_gt[col].values
        
        csv_to_vtp_direct(gt_vtp_data, os.path.join(args.out, 'enhanced_ground_truth_validation_complete.vtp'))
        
        # Nonlinear Physics - Deformation Statistics
        deformation_mae_mm = np.mean(deformation_absolute_error_mm)
        deformation_rmse_mm = np.sqrt(np.mean(deformation_absolute_error_mm**2))
        deformation_max_error_mm = np.max(deformation_absolute_error_mm)
        
        print(f'\n=== Nonlinear Physics - Deformation Error Statistics ===')
        print(f'[info] Mean Absolute Error: {deformation_mae_mm:.6f} mm ({deformation_mae_mm*1000:.2f} μm)')
        print(f'[info] RMSE: {deformation_rmse_mm:.6f} mm ({deformation_rmse_mm*1000:.2f} μm)')
        print(f'[info] Maximum Error: {deformation_max_error_mm:.6f} mm ({deformation_max_error_mm*1000:.2f} μm)')
        
        # Nonlinear Physics - Strain Statistics
        strain_mae = np.mean(strain_absolute_error)
        strain_rmse = np.sqrt(np.mean(strain_absolute_error**2))
        strain_max_error = np.max(strain_absolute_error)

        # CORRECTED: Calculate relative error statistics for reporting
        strain_relative_mae = np.mean(strain_relative_error_percent)
        strain_relative_rmse = np.sqrt(np.mean(strain_relative_error_percent**2))
        strain_relative_max = np.max(strain_relative_error_percent)

        print(f'\n=== Nonlinear Physics - Strain Error Statistics ===')
        print(f'[info] Mean Absolute Error: {strain_mae:.6f}')
        print(f'[info] RMSE: {strain_rmse:.6f}')
        print(f'[info] Maximum Error: {strain_max_error:.6f}')
        print(f'[info] Mean Relative Error: {strain_relative_mae:.2f}%')
        print(f'[info] RMSE Relative Error: {strain_relative_rmse:.2f}%')
        print(f'[info] Maximum Relative Error: {strain_relative_max:.2f}%')
                
    else:
        print(f'[warning] Ground truth file not found: {csv_path}')

if __name__ == '__main__':
    main()