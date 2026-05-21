#!/usr/bin/env python3
"""
Left Ventricle Deformation Reconstruction
- Hybrid RBF (Surface + Volume)
- Nonlinear Physics Constraints (Neo-Hookean)
- Incompressibility Constraint
- Bottom Boundary Constraint
- NO Pressure Boundary Condition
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
from sklearn.cluster import DBSCAN
from vtp_utils import save_csv_and_vtp

DTYPE = torch.float32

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
    J = torch.clamp(J, min=1e-6, max=1e6)
    
    # Right Cauchy-Green: C = F^T F
    C_tensor = torch.einsum('nij,nkj->nik', F, F)
    
    # First invariant with physical constraint
    I1 = torch.einsum('nii->n', C_tensor)
    I1 = torch.clamp(I1, min=3.0, max=1e6)
    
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
    """Bottom boundary: u = 0 at Z_min (fixed bottom face)."""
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
        # Try to fix or warn
        pass
    
    bounds = mesh.bounds
    lo, hi = bounds[0], bounds[1]
    points = []
    tries = 0
    need = N
    
    while need > 0 and tries < max_tries:
        M = int(math.ceil(need * overshoot))
        cand = rng.uniform(lo, hi, size=(M, 3))
        try:
            mask = mesh.contains(cand)
            inside = cand[mask]
            if len(inside) > 0:
                points.append(inside)
                need -= inside.shape[0]
        except:
            pass
        tries += 1
    
    if len(points) == 0:
        return np.empty((0, 3))
    
    P = np.concatenate(points, axis=0)
    if P.shape[0] < N:
        return P
    
    sel = fps_numpy(P, N)
    return P[sel]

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

class AdvancedRBFSampler_old:
    """Advanced RBF sampling with local influence for memory efficiency."""
    
    def __init__(self, device='cpu', min_neighbors=5, r_multiplier=2.0, sigma=None,
                 local_influence_threshold=5e7):
        self.device = device
        self.min_neighbors = min_neighbors
        self.r_multiplier = r_multiplier
        self.sigma = sigma
        self.local_influence_threshold = local_influence_threshold
        self.local_influence = False
        self.maxN = None
    
    def fps_naive(self, points: torch.Tensor, K: int) -> torch.Tensor:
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
            centroid = points[farthest, :].view(1, 3)
            dist = torch.sum((points - centroid) ** 2, dim=1)
            mask = dist < dists
            dists[mask] = dist[mask]
            farthest = torch.argmax(dists).item()
            
        return indices
    
    def sample_rbfs_from_mesh(self, mesh_verts: torch.Tensor, mesh_faces: torch.Tensor,
                             num_rbfs: int, sampling: str = "uniform",
                             overshoot: float = 3.0) -> Tuple[torch.Tensor, torch.Tensor]:
        if sampling == "uniform":
            indices = self.fps_naive(mesh_verts, num_rbfs)
            centers = mesh_verts[indices]
        else:
            indices = self.fps_naive(mesh_verts, num_rbfs)
            centers = mesh_verts[indices]
            
        if self.sigma is None:
            sigma = auto_sigma(centers, k=6, r_multiplier=self.r_multiplier)
        else:
            sigma = self.sigma
            
        return centers, sigma

def sample_surface_rbfs_advanced_old(mesh: trimesh.Trimesh, num_centers: int,
                                 sampling: str = "uniform", device='cpu',
                                 overshoot: float = 3.0, r_multiplier: float = 2.0,
                                 local_influence_threshold: float = 5e7) :
    verts = torch.as_tensor(mesh.vertices, dtype=DTYPE, device=device)
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=device)
    
    sampler = AdvancedRBFSampler(
        device=device,
        r_multiplier=r_multiplier,
        local_influence_threshold=local_influence_threshold
    )
    
    centers, sigma = sampler.sample_rbfs_from_mesh(
        verts, faces, num_centers,
        sampling=sampling,
        overshoot=overshoot
    )
    
    centers_np = centers.detach().cpu().numpy()
    sigma_np = sigma.detach().cpu().numpy()
    
    return centers_np, sigma_np, sampler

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

def sample_surface_rbfs_advanced(mesh: trimesh.Trimesh, num_centers: int,
                                 sampling: str = "uniform", device='cpu',
                                 overshoot: float = 3.0, r_multiplier: float = 2.0,
                                 local_influence_threshold: float = 5e7) -> Tuple[np.ndarray, np.ndarray, AdvancedRBFSampler]:
    """Wrapper function to maintain existing API."""
    verts = torch.as_tensor(mesh.vertices, dtype=DTYPE, device=device)
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=device)
    
    sampler = AdvancedRBFSampler(
        device=device,
        r_multiplier=r_multiplier,
        local_influence_threshold=local_influence_threshold
    )
    
    centers, sigma = sampler.sample_rbfs_from_mesh(
        verts, faces, num_centers,
        sampling=sampling,
        overshoot=overshoot
    )
    
    centers_np = centers.detach().cpu().numpy()
    sigma_np = sigma.detach().cpu().numpy()
    
    return centers_np, sigma_np, sampler



# ============================================================================
# HYBRID RBF FITTING WITH PHYSICS (NONLINEAR ONLY)
# ============================================================================

def fit_lv_deformation(X_surf: torch.Tensor, u_surf: torch.Tensor,
                       C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                       sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                       X_interior: torch.Tensor, X_bottom: torch.Tensor,
                       n_iter: int, lr0: float, lrF: float,
                       alpha: float, beta: float, gamma: float, epsilon: float, delta: float,
                       mu: float, K_bulk: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit hybrid RBF with nonlinear physics constraints.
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
        
        # Progress
        if it % 100 == 0:
            boundary_error = torch.norm(u_pred - u_surf, dim=1).mean().item()
            print(f"Iter {it}: loss={loss.item():.6f} "
                  f"(boundary={boundary_error:.8f}mm, "
                  f"bottom={loss_bottom.item() if isinstance(loss_bottom, torch.Tensor) else 0:.6f}, "
                  f"hyperelastic={loss_hyperelastic.item() if isinstance(loss_hyperelastic, torch.Tensor) else 0:.6f}, "
                  f"incomp={loss_incomp.item() if isinstance(loss_incomp, torch.Tensor) else 0:.6f})")
    
    return W_surf.detach(), W_coarse.detach(), W_fine.detach()

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_hybrid_deformation_and_strain(P: torch.Tensor, 
                                          C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                                          sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                                          W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                                          green: bool = True, block: int = 50000) -> Tuple[torch.Tensor, torch.Tensor]:
    device = P.device
    N = P.shape[0]
    ux = torch.empty((N, 3), dtype=DTYPE, device=device)
    vm = torch.empty((N,), dtype=DTYPE, device=device)
    B = block
    I3 = torch.eye(3, dtype=DTYPE, device=device)
    
    for s in range(0, N, B):
        e = min(s + B, N)
        P_batch = P[s:e]
        
        dist_surf = torch.cdist(P_batch, C_surf)
        dist_coarse = torch.cdist(P_batch, C_coarse)
        dist_fine = torch.cdist(P_batch, C_fine)
        
        A_surf = gaussian_phi(dist_surf, sigma_surf)
        A_coarse = gaussian_phi(dist_coarse, sigma_coarse)
        A_fine = gaussian_phi(dist_fine, sigma_fine)
        
        u_batch = A_surf @ W_surf + A_coarse @ W_coarse + A_fine @ W_fine
        ux[s:e] = u_batch
        
        # Gradients
        grad_phi_surf = gaussian_grad_phi(P_batch, C_surf, sigma_surf)
        grad_phi_coarse = gaussian_grad_phi(P_batch, C_coarse, sigma_coarse)
        grad_phi_fine = gaussian_grad_phi(P_batch, C_fine, sigma_fine)
        
        grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
        grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
        grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
        grad_u = grad_u_surf + grad_u_coarse + grad_u_fine
        
        if green:
            F = I3 + grad_u
            C_tensor = torch.einsum('nij,nkj->nik', F, F)
            E_tensor = 0.5 * (C_tensor - I3)
            eps = E_tensor
        else:
            eps = 0.5 * (grad_u + grad_u.transpose(1, 2))
            
        # Von Mises
        tr_eps = torch.einsum('nii->n', eps)
        dev_eps = eps - (tr_eps[:, None, None] / 3.0) * I3[None, :, :]
        von_mises = torch.sqrt(1.5 * torch.einsum('nij,nij->n', dev_eps, dev_eps))
        vm[s:e] = von_mises
        
    return ux, vm

def csv_to_vtp_direct(data_dict, output_file):
    print(f"Converting data to VTP format: {output_file}")
    points = np.column_stack([
        data_dict['Points:0'],
        data_dict['Points:1'], 
        data_dict['Points:2']
    ]).astype(np.float64)
    
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points))
    
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_points)
    
    vertices = vtk.vtkCellArray()
    for i in range(len(points)):
        vertices.InsertNextCell(1)
        vertices.InsertCellPoint(i)
    polydata.SetVerts(vertices)
    
    coord_keys = ['Points:0', 'Points:1', 'Points:2']
    feature_keys = [key for key in data_dict.keys() if key not in coord_keys]
    
    for key in feature_keys:
        arr = numpy_to_vtk(np.ascontiguousarray(data_dict[key]), deep=True)
        arr.SetName(key)
        polydata.GetPointData().AddArray(arr)
    
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(output_file)
    writer.SetInputData(polydata)
    writer.Write()
    print(f"Successfully wrote VTP file: {output_file}")

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    class Args:
        # Input/Output
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ref = os.path.join(base_dir, "LV_static_100k_nodes", "undeformed.stl")
        defo = os.path.join(base_dir, "LV_static_100k_nodes", "LV_deformed_cube_from_csv_100k.stl")
        out = "lv_reconstruction_results4"
        
        # Surface RBF parameters
        surf_centres = 2000
        surf_sampling = "uniform"
        surf_overshoot = 3.0
        
        # Volume RBF parameters
        vol_centres_coarse = 2000
        vol_centres_fine = 5000
        interior_points = 6000
        
        # RBF parameters
        sigma = "auto"
        r_multiplier_surf = 1.5
        r_multiplier_coarse = 3.0
        r_multiplier_fine = 1.5
        
        # Material parameters (Pa)
        E = 500000.0
        nu = 0.45
        
        # Optimization
        n_iter = 10000
        lr0 = 1e-3
        lrF = 1e-6
        
        # Loss weights
        alpha = 1000.0       # Surface boundary weight
        beta = 1e-6          # Regularization weight
        gamma = 1.0         # Incompressibility
        epsilon = 1.0       # Hyperelasticity
        delta = 1000.0       # Base boundary weight
        
        # System
        device = "cuda"
        seed = 234
        green = True

    args = Args()
    
    # Setup
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"[info] Device: {device}", flush=True)
    print(f"[info] Left Ventricle Deformation Reconstruction", flush=True)
    
    # Compute material parameters
    mu = args.E / (2.0 * (1.0 + args.nu))
    K_bulk = args.E / (3.0 * (1.0 - 2.0 * args.nu))
    print(f"[info] Material: E={args.E} Pa, nu={args.nu} -> mu={mu:.1f} Pa, K={K_bulk:.1f} Pa", flush=True)
    
    # Load meshes
    print(f'\n[info] Loading STL files...', flush=True)
    try:
        mesh_ref: trimesh.Trimesh = trimesh.load(args.ref, force='mesh')
        mesh_def: trimesh.Trimesh = trimesh.load(args.defo, force='mesh')
        print(f"[info] Loaded mesh with {len(mesh_ref.vertices)} vertices", flush=True)
    except Exception as e:
        print(f"[ERROR] Failed to load STL files: {e}", flush=True)
        return

    # Convert from meters to millimeters
    Vref = np.asarray(mesh_ref.vertices)
    Vdef = np.asarray(mesh_def.vertices)
    
    if Vref.max() < 10.0:
        scale_factor = 1000.0
        print(f"[info] Scaling geometry by {scale_factor} (m -> mm)", flush=True)
        Vref = Vref * scale_factor
        Vdef = Vdef * scale_factor
        mesh_ref.vertices = mesh_ref.vertices * scale_factor
        mesh_def.vertices = mesh_def.vertices * scale_factor
    
    D_np = Vdef - Vref
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------------
    # 1. BASE BOUNDARY DETECTION (Top of LV)
    # ------------------------------------------------------------------------
    print('\n=== STEP 1: Base Boundary Detection ===', flush=True)

    # Base boundary at Z_max (top of LV where it's fixed)
    z_max = Vref[:, 2].max()
    z_tolerance = 0.5  # mm
    base_mask = np.abs(Vref[:, 2] - z_max) < z_tolerance
    base_idx = np.where(base_mask)[0]
    X_base_np = Vref[base_idx]

    print(f"[info] Base boundary: {len(base_idx)} vertices at Z={z_max:.2f}mm", flush=True)
    
    # ------------------------------------------------------------------------
    # 2. RBF SAMPLING
    # ------------------------------------------------------------------------
    print('\n=== STEP 2: RBF Center Sampling ===', flush=True)
    
    # Surface centers
    print(f"[info] Sampling {args.surf_centres} surface centers...", flush=True)
    if args.surf_sampling == "uniform":
        surf_indices = fps_numpy(Vref, args.surf_centres)
        C_surf_np = Vref[surf_indices]
    else:
        C_surf_np, _, _ = sample_surface_rbfs_advanced(
            mesh_ref, args.surf_centres, 
            sampling=args.surf_sampling,
            device=device,
            overshoot=args.surf_overshoot,
            r_multiplier=args.r_multiplier_surf
        )
    
    # Volume centers
    print(f"[info] Sampling volume centers (coarse={args.vol_centres_coarse}, fine={args.vol_centres_fine})...", flush=True)
    try:
        C_coarse_np = sample_volume_points(mesh_ref, args.vol_centres_coarse, rng)
        C_fine_np = sample_volume_points(mesh_ref, args.vol_centres_fine, rng)
    except:
        C_coarse_np = near_surface_interior(mesh_ref, args.vol_centres_coarse, rng)
        C_fine_np = near_surface_interior(mesh_ref, args.vol_centres_fine, rng)
    
    # Interior points for physics
    print(f"[info] Sampling {args.interior_points} interior points for physics...", flush=True)
    try:
        X_interior_np = sample_volume_points(mesh_ref, args.interior_points, rng)
    except:
        X_interior_np = near_surface_interior(mesh_ref, args.interior_points, rng)
    
    # ------------------------------------------------------------------------
    # 2.5 VISUALIZATION
    # ------------------------------------------------------------------------
    print('\n=== STEP 2.5: Visualizing RBF Distribution ===', flush=True)
    
    # 1. Surface RBFs
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot mesh surface with connectivity (simplified for performance)
    try:
        # Simplify to ~3000 faces for reasonable matplotlib performance
        mesh_vis = mesh_ref.simplify_quadratic_decimation(3000)
        ax.plot_trisurf(mesh_vis.vertices[:,0], mesh_vis.vertices[:,1], mesh_vis.vertices[:,2],
                        triangles=mesh_vis.faces, color='whitesmoke', alpha=0.4, edgecolor='lightgray', linewidth=0.1)
        # Dummy plot for legend
        ax.plot([], [], [], color='lightgray', label='Mesh Surface')
    except Exception as e:
        print(f"[info] Visualization simplification failed: {e}")
        indices = np.random.choice(Vref.shape[0], min(5000, Vref.shape[0]), replace=False)
        ax.scatter(Vref[indices, 0], Vref[indices, 1], Vref[indices, 2], 
                   c='gray', s=2, alpha=0.4, label='Mesh Surface')
    
    # Plot Surface RBF centers
    ax.scatter(C_surf_np[:, 0], C_surf_np[:, 1], C_surf_np[:, 2], 
               c='deeppink', s=20, marker='o', label=f'Surface RBFs ({len(C_surf_np)})')
    
    # Remove grid and axes for clean visualization
    ax.set_axis_off()
    
    # Set equal aspect ratio
    all_pts = np.concatenate([Vref, C_surf_np], axis=0)
    x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
    y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
    z_min, z_max = all_pts[:, 2].min(), all_pts[:, 2].max()
    
    # Use box_aspect to fit data tightly while preserving aspect ratio
    ax.set_box_aspect((x_max-x_min, y_max-y_min, z_max-z_min))
    
    plt.savefig(os.path.join(args.out, 'surface_rbf_distribution.png'), dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"[info] Saved surface_rbf_distribution.png", flush=True)

    # 2. Volume RBFs
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot mesh surface (very transparent)
    ax.scatter(Vref[indices, 0], Vref[indices, 1], Vref[indices, 2], 
               c='gray', s=1, alpha=0.2, label='Mesh Surface')
    
    # Plot Coarse RBFs
    ax.scatter(C_coarse_np[:, 0], C_coarse_np[:, 1], C_coarse_np[:, 2], 
               c='blue', s=20, marker='^', label=f'Coarse RBFs ({len(C_coarse_np)})')
               
    # Plot Fine RBFs
    ax.scatter(C_fine_np[:, 0], C_fine_np[:, 1], C_fine_np[:, 2], 
               c='green', s=5, marker='.', alpha=0.6, label=f'Fine RBFs ({len(C_fine_np)})')
    
    # Remove grid and axes
    ax.set_axis_off()
    
    ax.set_box_aspect((x_max-x_min, y_max-y_min, z_max-z_min))
    
    plt.savefig(os.path.join(args.out, 'volume_rbf_distribution.png'), dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"[info] Saved volume_rbf_distribution.png", flush=True)

    # ------------------------------------------------------------------------
    # 3. PREPARE TENSORS
    # ------------------------------------------------------------------------
    print('\n=== STEP 3: Preparing Tensors ===', flush=True)
    
    X_surf = to_torch(Vref, device)
    u_surf = to_torch(D_np, device)
    X_base = to_torch(X_base_np, device)
    
    C_surf = to_torch(C_surf_np, device)
    C_coarse = to_torch(C_coarse_np, device)
    C_fine = to_torch(C_fine_np, device)
    
    X_interior = to_torch(X_interior_np, device)
    
    # Compute RBF widths
    print("[info] Computing RBF widths...", flush=True)
    sigma_surf = auto_sigma(C_surf, k=6, r_multiplier=args.r_multiplier_surf)
    sigma_coarse = auto_sigma(C_coarse, k=6, r_multiplier=args.r_multiplier_coarse)
    sigma_fine = auto_sigma(C_fine, k=6, r_multiplier=args.r_multiplier_fine)
    
    # ------------------------------------------------------------------------
    # 4. OPTIMIZATION
    # ------------------------------------------------------------------------
    print('\n=== STEP 4: RBF Optimization ===', flush=True)
    
    W_surf, W_coarse, W_fine = fit_lv_deformation(
        X_surf, u_surf,
        C_surf, C_coarse, C_fine,
        sigma_surf, sigma_coarse, sigma_fine,
        X_interior, X_base,
        args.n_iter, args.lr0, args.lrF,
        args.alpha, args.beta, args.gamma, args.epsilon, args.delta,
        mu, K_bulk
    )
    
    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    # 5. EVALUATION WITH GROUND TRUTH
    # ------------------------------------------------------------------------
    print('\n=== STEP 5: Evaluation with Ground Truth ===', flush=True)
    
    # Load ground truth data
    gt_csv_path = os.path.join(args.base_dir, "LV_merged_ansys_data_100k_nodes.csv")
    if os.path.exists(gt_csv_path):
        print(f"[info] Loading ground truth from {gt_csv_path}", flush=True)
        df_gt = pd.read_csv(gt_csv_path)
        
        # Extract ground truth coordinates (in meters, convert to mm)
        gt_coords_ref = np.column_stack([
            df_gt['LOCX'].values * 1000.0,  # Convert m to mm
            df_gt['LOCY'].values * 1000.0,
            df_gt['LOCZ'].values * 1000.0
        ])
        
        gt_coords_def = np.column_stack([
            df_gt['DEFX'].values * 1000.0,  # Convert m to mm
            df_gt['DEFY'].values * 1000.0,
            df_gt['DEFZ'].values * 1000.0
        ])
        
        # Ground truth displacements (in meters, convert to mm)
        gt_disp = np.column_stack([
            df_gt['UX'].values * 1000.0,  # Convert m to mm
            df_gt['UY'].values * 1000.0,
            df_gt['UZ'].values * 1000.0
        ])
        
        # Ground truth strain and stress
        gt_strain = df_gt['strain'].values
        gt_stress = df_gt['stress'].values
        gt_deformation = df_gt['deformation'].values * 1000.0  # Convert m to mm
        
        print(f"[info] Loaded {len(gt_coords_ref)} ground truth points", flush=True)
        print(f"[info] GT displacement range: {np.linalg.norm(gt_disp, axis=1).min():.6f} to {np.linalg.norm(gt_disp, axis=1).max():.6f} mm", flush=True)
        print(f"[info] GT strain range: {gt_strain.min():.6f} to {gt_strain.max():.6f}", flush=True)
        
        # Evaluate predictions at ground truth locations
        print(f"[info] Evaluating predictions at ground truth locations...", flush=True)
        X_gt = to_torch(gt_coords_ref, device)
        
        u_pred, vm_pred = evaluate_hybrid_deformation_and_strain(
            X_gt, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
            W_surf, W_coarse, W_fine, green=args.green
        )
        
        u_pred_np = u_pred.detach().cpu().numpy()
        vm_pred_np = vm_pred.detach().cpu().numpy()
        
        # Compute errors
        disp_error = u_pred_np - gt_disp
        disp_error_mag = np.linalg.norm(disp_error, axis=1)
        disp_gt_mag = np.linalg.norm(gt_disp, axis=1)
        
        strain_error = vm_pred_np - gt_strain
        strain_error_abs = np.abs(strain_error)
        
        # Compute relative errors (avoiding division by zero)
        disp_rel_error = np.zeros_like(disp_error_mag)
        nonzero_mask = disp_gt_mag > 1e-9
        disp_rel_error[nonzero_mask] = disp_error_mag[nonzero_mask] / disp_gt_mag[nonzero_mask]
        
        strain_rel_error = np.zeros_like(strain_error)
        strain_nonzero_mask = np.abs(gt_strain) > 1e-9
        strain_rel_error[strain_nonzero_mask] = strain_error[strain_nonzero_mask] / gt_strain[strain_nonzero_mask]
        
        # Print error statistics
        print(f"\n=== Error Statistics ===", flush=True)
        print(f"Displacement Error:", flush=True)
        print(f"  Mean absolute error: {disp_error_mag.mean():.6f} mm", flush=True)
        print(f"  Median absolute error: {np.median(disp_error_mag):.6f} mm", flush=True)
        print(f"  Max absolute error: {disp_error_mag.max():.6f} mm", flush=True)
        print(f"  RMSE: {np.sqrt((disp_error_mag**2).mean()):.6f} mm", flush=True)
        if nonzero_mask.any():
            print(f"  Mean relative error: {disp_rel_error[nonzero_mask].mean()*100:.2f}%", flush=True)
            print(f"  Median relative error: {np.median(disp_rel_error[nonzero_mask])*100:.2f}%", flush=True)
        
        print(f"\nStrain Error:", flush=True)
        print(f"  Mean absolute error: {strain_error_abs.mean():.6f}", flush=True)
        print(f"  Median absolute error: {np.median(strain_error_abs):.6f}", flush=True)
        print(f"  Max absolute error: {strain_error_abs.max():.6f}", flush=True)
        print(f"  RMSE: {np.sqrt((strain_error**2).mean()):.6f}", flush=True)
        if strain_nonzero_mask.any():
            print(f"  Mean relative error: {np.abs(strain_rel_error[strain_nonzero_mask]).mean()*100:.2f}%", flush=True)
            print(f"  Median relative error: {np.median(np.abs(strain_rel_error[strain_nonzero_mask]))*100:.2f}%", flush=True)
        
        # Save ground truth comparison results
        gt_comparison_data = {
            "Points:0": gt_coords_def[:, 0],
            "Points:1": gt_coords_def[:, 1],
            "Points:2": gt_coords_def[:, 2],
            "original_x": gt_coords_ref[:, 0],
            "original_y": gt_coords_ref[:, 1],
            "original_z": gt_coords_ref[:, 2],
            # Predictions
            "pred_disp_x": u_pred_np[:, 0],
            "pred_disp_y": u_pred_np[:, 1],
            "pred_disp_z": u_pred_np[:, 2],
            "pred_disp_mag": np.linalg.norm(u_pred_np, axis=1),
            "pred_strain": vm_pred_np,
            # Ground truth
            "gt_disp_x": gt_disp[:, 0],
            "gt_disp_y": gt_disp[:, 1],
            "gt_disp_z": gt_disp[:, 2],
            "gt_disp_mag": disp_gt_mag,
            "gt_strain": gt_strain,
            "gt_stress": gt_stress,
            "gt_deformation": gt_deformation,
            # Errors
            "disp_error_x": disp_error[:, 0],
            "disp_error_y": disp_error[:, 1],
            "disp_error_z": disp_error[:, 2],
            "disp_error_mag": disp_error_mag,
            "disp_rel_error": disp_rel_error,
            "strain_error": strain_error,
            "strain_error_abs": strain_error_abs,
            "strain_rel_error": strain_rel_error
        }
        
        df_comparison = pd.DataFrame(gt_comparison_data)
        comparison_csv = os.path.join(args.out, "ground_truth_comparison.csv")
        comparison_vtp = os.path.join(args.out, "ground_truth_comparison.vtp")
        
        df_comparison.to_csv(comparison_csv, index=False)
        csv_to_vtp_direct(gt_comparison_data, comparison_vtp)
        
        print(f"\n[info] Ground truth comparison saved to:", flush=True)
        print(f"  CSV: {comparison_csv}", flush=True)
        print(f"  VTP: {comparison_vtp}", flush=True)
        
    else:
        print(f"[warning] Ground truth file not found: {gt_csv_path}", flush=True)
        print(f"[info] Skipping ground truth evaluation", flush=True)
    
    # ------------------------------------------------------------------------
    # 6. EVALUATE ON INTERIOR POINTS (Original evaluation)
    # ------------------------------------------------------------------------
    print('\n=== STEP 6: Interior Volume Evaluation ===', flush=True)
    
    # Evaluate on volume points
    u_vol, vm_vol = evaluate_hybrid_deformation_and_strain(
        X_interior, C_surf, C_coarse, C_fine, sigma_surf, sigma_coarse, sigma_fine,
        W_surf, W_coarse, W_fine, green=args.green
    )
    
    u_vol_np = u_vol.detach().cpu().numpy()
    vm_vol_np = vm_vol.detach().cpu().numpy()
    P_def_np = X_interior_np + u_vol_np
    
    print(f"Interior displacement range: {u_vol_np.min():.6f} to {u_vol_np.max():.6f} mm", flush=True)
    print(f"Interior strain range: {vm_vol_np.min():.6f} to {vm_vol_np.max():.6f}", flush=True)
    
    # Save interior results
    volume_data = {
        "Points:0": P_def_np[:, 0], "Points:1": P_def_np[:, 1], "Points:2": P_def_np[:, 2],
        "original_x": X_interior_np[:, 0], "original_y": X_interior_np[:, 1], "original_z": X_interior_np[:, 2],
        "strain": vm_vol_np,
        "displacement_x": u_vol_np[:, 0], "displacement_y": u_vol_np[:, 1], "displacement_z": u_vol_np[:, 2],
        "displacement_magnitude": np.linalg.norm(u_vol_np, axis=1)
    }
    
    csv_to_vtp_direct(volume_data, os.path.join(args.out, "volume_results.vtp"))
    print(f"\n[info] All results saved to {args.out}", flush=True)

if __name__ == '__main__':
    main()

