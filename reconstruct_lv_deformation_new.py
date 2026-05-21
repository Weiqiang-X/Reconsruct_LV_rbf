#!/usr/bin/env python3 -u
"""
Left Ventricle Deformation Reconstruction from ANSYS STLs
--------------------------------------------------------------
Reconstruct LV deformation using hybrid RBF with physics constraints.
Boundary conditions:
- Base (Z_max): Fixed (u = 0)
- Inner wall: Pressure 10000 Pa
- Outer wall: Free (traction-free)
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import trimesh
import torch
import vtk
from vtk.util.numpy_support import numpy_to_vtk

# Force unbuffered output
sys.stdout.flush()
sys.stderr.flush()

print("[START] Importing modules...", flush=True)

# Import ALL functions from existing code to preserve structure
from strain_field_nonlinear import (
    to_torch, auto_sigma, gaussian_phi, gaussian_grad_phi,
    neo_hookean_constraint, incompressibility_constraint,
    fps_numpy, sample_volume_points, near_surface_interior,
    AdvancedRBFSampler, sample_surface_rbfs_advanced, sample_volume_rbfs_advanced,
    evaluate_hybrid_deformation_and_strain, csv_to_vtp_direct,
    DTYPE
)

print("[START] Imports complete!", flush=True)

# ============================================================================
# VISUALIZATION UTILS
# ============================================================================

def save_individual_surfaces(mesh: trimesh.Trimesh, classification: dict, output_dir: str):
    """Save individual VTP files for inner wall, outer wall, and base for verification."""
    vertices = np.asarray(mesh.vertices)
    
    for label, indices in classification.items():
        if len(indices) == 0:
            continue
            
        points = vertices[indices]
        data = {
            "Points:0": points[:, 0],
            "Points:1": points[:, 1],
            "Points:2": points[:, 2]
        }
        
        filename = os.path.join(output_dir, f"surface_{label}.vtp")
        csv_to_vtp_direct(data, filename)
        print(f"[info] Saved {label} visualization to {filename} ({len(indices)} vertices)", flush=True)

def save_rbf_visualization(C_surf: np.ndarray, C_coarse: np.ndarray, C_fine: np.ndarray, output_dir: str):
    """Save RBF centers to VTP for visualization."""
    
    def save_centers(centers, name):
        data = {
            "Points:0": centers[:, 0],
            "Points:1": centers[:, 1],
            "Points:2": centers[:, 2]
        }
        filename = os.path.join(output_dir, f"rbf_centers_{name}.vtp")
        csv_to_vtp_direct(data, filename)
        print(f"[info] Saved {name} RBF centers to {filename} ({len(centers)} points)", flush=True)

    save_centers(C_surf, "surface")
    save_centers(C_coarse, "volume_coarse")
    save_centers(C_fine, "volume_fine")

def save_full_geometry_with_labels(mesh: trimesh.Trimesh, classification: dict, output_dir: str):
    """Save complete geometry with surface labels as a single VTP file."""
    vertices = np.asarray(mesh.vertices)
    N = len(vertices)
    
    # Create label array: 1=inner, 2=outer, 3=base
    labels = np.zeros(N, dtype=int)
    labels[classification['inner_wall']] = 1
    labels[classification['outer_wall']] = 2
    labels[classification['base']] = 3
    
    data = {
        "Points:0": vertices[:, 0],
        "Points:1": vertices[:, 1],
        "Points:2": vertices[:, 2],
        "surface_label": labels.astype(float)
    }
    
    filename = os.path.join(output_dir, "geometry_with_labels.vtp")
    csv_to_vtp_direct(data, filename)
    print(f"[info] Saved full geometry with labels to {filename}", flush=True)
    print(f"       Labels: 1=inner_wall, 2=outer_wall, 3=base", flush=True)

# ============================================================================
# SURFACE CLASSIFICATION VIA RAY-CASTING
# ============================================================================

def classify_lv_surfaces(mesh: trimesh.Trimesh, z_tolerance: float = 0.5) -> dict:
    """
    Classify left ventricle mesh vertices into inner wall, outer wall, and base.
    
    Method: Ray-casting from Base Center.
    - Source: Center of the base (centroid of base vertices), shifted slightly down.
    - Target: Each non-base vertex.
    - Logic:
        - Cast ray from Source to Vertex.
        - Count intersections along the ray (no distance limit, max 100mm).
        - 1 hit (Target only) -> Inner Wall.
        - >=2 hits (Inner Wall + Target) -> Outer Wall.
    """
    vertices = np.asarray(mesh.vertices)
    
    # STEP 1: Identify Base vertices (Z ≈ Z_max)
    z_max = vertices[:, 2].max()
    base_mask = np.abs(vertices[:, 2] - z_max) < z_tolerance
    base_indices = np.where(base_mask)[0]
    
    print(f"[info] Base identification: Z_max={z_max:.2f}, found {len(base_indices)} base vertices", flush=True)
    
    # STEP 2: Prepare for Ray-Casting
    non_base_mask = ~base_mask
    non_base_indices = np.where(non_base_mask)[0]
    
    if len(non_base_indices) == 0:
        return {'inner_wall': np.array([], dtype=int), 
                'outer_wall': np.array([], dtype=int), 
                'base': base_indices}
    
    # Define Source Point: Centroid of base vertices
    base_verts = vertices[base_indices]
    if len(base_verts) > 0:
        base_center = np.mean(base_verts, axis=0)
    else:
        # Fallback if no base vertices found (unlikely)
        base_center = np.array([0.0, 0.0, z_max])
    
    # Shift source slightly down (into the cavity) to avoid coplanar issues with base
    source_point = base_center.copy()
    source_point[2] -= 1.0
        
    print(f"[info] Ray Source (Base Center - 1.0mm): ({source_point[0]:.2f}, {source_point[1]:.2f}, {source_point[2]:.2f})", flush=True)
    
    # Target vertices
    targets = vertices[non_base_indices]
    
    # Construct Rays: Source -> Target
    # Direction = Target - Source
    ray_vectors = targets - source_point
    target_distances = np.linalg.norm(ray_vectors, axis=1)
    
    # Normalize directions
    # Avoid division by zero
    valid_dirs = target_distances > 1e-6
    ray_directions = np.zeros_like(ray_vectors)
    ray_directions[valid_dirs] = ray_vectors[valid_dirs] / target_distances[valid_dirs, None]
    
    # Repeat source for all rays
    ray_origins = np.tile(source_point, (len(targets), 1))
    
    print(f"[info] Casting {len(targets)} rays (max distance 100mm)...", flush=True)
    
    # Run Ray Intersection
    # locations: (M, 3) intersection points
    # index_ray: (M,) index of the ray that hit
    # index_tri: (M,) index of the triangle that was hit
    locations, index_ray, index_tri = mesh.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_directions
    )
    
    # STEP 3: Analyze Hits
    # Count all hits within 100mm from source
    hit_vectors = locations - source_point
    hit_distances = np.linalg.norm(hit_vectors, axis=1)
    
    # Filter hits: distance > epsilon (avoid source) and < 100mm (max LV dimension)
    epsilon = 1e-3
    max_distance = 100.0  # mm
    is_valid_hit = (hit_distances > epsilon) & (hit_distances < max_distance)
    
    # Count valid hits for each ray
    hit_counts = np.bincount(index_ray, weights=is_valid_hit.astype(float), minlength=len(targets))
    
    # Classification
    # 1 hit -> Inner Wall (Only target hit)
    # >=2 hits -> Outer Wall (Inner Wall + Target hit)
    is_inner = hit_counts < 1.5 # == 1 (or 0 if target missed, but unlikely)
    is_outer = hit_counts >= 1.5 # >= 2
    
    inner_local_indices = np.where(is_inner)[0]
    outer_local_indices = np.where(is_outer)[0]
    
    inner_wall = non_base_indices[inner_local_indices]
    outer_wall = non_base_indices[outer_local_indices]
    
    print(f"[info] Surface classification complete:", flush=True)
    print(f"       Inner wall: {len(inner_wall)} vertices", flush=True)
    print(f"       Outer wall: {len(outer_wall)} vertices", flush=True)
    print(f"       Base: {len(base_indices)} vertices", flush=True)
    
    return {'inner_wall': inner_wall, 'outer_wall': outer_wall, 'base': base_indices}

# ============================================================================
# PRESSURE BOUNDARY CONDITION
# ============================================================================

def pressure_boundary_loss(P_inner: torch.Tensor, normals_inner: torch.Tensor, pressure: float,
                           C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                           sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                           W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                           mu: float, K_bulk: float, batch_size: int = 5000) -> torch.Tensor:
    """
    Pressure boundary condition: σ·n = -p·n on inner wall.
    
    For Neo-Hookean material:
    σ = μ(F - F^-T) + K*ln(J)*F^-T
    
    Args:
        P_inner: Inner wall points [N, 3]
        normals_inner: Inner wall normals [N, 3] (pointing inward)
        pressure: Applied pressure (Pa) - positive = compressive
        C_surf, C_coarse, C_fine: RBF centers
        sigma_surf, sigma_coarse, sigma_fine: RBF widths
        W_surf, W_coarse, W_fine: RBF weights
        mu: Shear modulus (Pa)
        K_bulk: Bulk modulus (Pa)
    
    Returns:
        Pressure boundary loss
    """
    if P_inner.shape[0] == 0:
        return torch.tensor(0.0, device=P_inner.device)
    
    N = P_inner.shape[0]
    total_loss = 0.0
    I3 = torch.eye(3, dtype=DTYPE, device=P_inner.device)
    
    for i in range(0, N, batch_size):
        end_idx = min(i + batch_size, N)
        P_batch = P_inner[i:end_idx]
        n_batch = normals_inner[i:end_idx]
        
        # Compute deformation gradient F = I + ∇u
        grad_phi_surf = gaussian_grad_phi(P_batch, C_surf, sigma_surf)
        grad_phi_coarse = gaussian_grad_phi(P_batch, C_coarse, sigma_coarse)
        grad_phi_fine = gaussian_grad_phi(P_batch, C_fine, sigma_fine)
        
        grad_u_surf = torch.einsum('nmk,mq->nqk', grad_phi_surf, W_surf)
        grad_u_coarse = torch.einsum('nmk,mq->nqk', grad_phi_coarse, W_coarse)
        grad_u_fine = torch.einsum('nmk,mq->nqk', grad_phi_fine, W_fine)
        grad_u = grad_u_surf + grad_u_coarse + grad_u_fine
        
        F = I3[None, :, :] + grad_u  # [batch, 3, 3]
        
        # Compute J = det(F)
        J = torch.det(F)
        J = torch.clamp(J, min=0.1, max=10.0)  # Avoid extreme values
        
        # Compute F^-1 and F^-T
        F_inv = torch.inverse(F)
        F_inv_T = F_inv.transpose(1, 2)
        
        # Cauchy stress: σ = μ(F - F^-T) + K*ln(J)*F^-T
        sigma = mu * (F - F_inv_T) + K_bulk * torch.log(J)[:, None, None] * F_inv_T
        
        # Traction: t = σ·n
        traction = torch.einsum('nij,nj->ni', sigma, n_batch)
        
        # Expected traction: t_expected = -p·n (pressure acts inward)
        traction_expected = -pressure * n_batch
        
        # Loss: ||t - t_expected||^2
        residual = traction - traction_expected
        total_loss += (residual ** 2).sum()
    
    return total_loss / N

def bottom_boundary_constraint(P_bottom: torch.Tensor,
                              C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                              sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                              W_surf: torch.Tensor, W_coarse: torch.Tensor, W_fine: torch.Tensor,
                              batch_size: int = 5000) -> torch.Tensor:
    """Bottom boundary: u = 0 at base (fixed)."""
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
# OPTIMIZATION FUNCTION
# ============================================================================

def fit_lv_deformation(X_surf: torch.Tensor, u_surf: torch.Tensor,
                       C_surf: torch.Tensor, C_coarse: torch.Tensor, C_fine: torch.Tensor,
                       sigma_surf: torch.Tensor, sigma_coarse: torch.Tensor, sigma_fine: torch.Tensor,
                       X_interior: torch.Tensor, X_bottom: torch.Tensor,
                       n_iter: int, lr0: float, lrF: float,
                       alpha: float, beta: float, gamma: float, epsilon: float, delta: float,
                       mu: float, K_bulk: float):
    """
    Fit hybrid RBF with nonlinear physics constraints (same as strain_field_nonlinear.py).
    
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
            param_group["lr"] = new_lr
        
        # Progress
        if it % 100 == 0:
            boundary_error = torch.norm(u_pred - u_surf, dim=1).mean().item()
            print(f"Iter {it}: loss={loss.item():.6f} "
                  f"(boundary={boundary_error:.8f}mm, "
                  f"bottom={loss_bottom.item() if isinstance(loss_bottom, torch.Tensor) else 0:.6f}, "
                  f"hyperelastic={loss_hyperelastic.item() if isinstance(loss_hyperelastic, torch.Tensor) else 0:.6f}, "
                  f"incomp={loss_incomp.item() if isinstance(loss_incomp, torch.Tensor) else 0:.6f})")
    
    return W_surf.detach(), W_coarse.detach(), W_fine.detach()

def main():
    """Main execution for left ventricle deformation reconstruction."""
    
    print("[MAIN] Starting main function...", flush=True)
    
    class Args:
        # Input/Output
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ref = os.path.join(base_dir, "LV_static_100k_nodes", "undeformed.stl")
        defo = os.path.join(base_dir, "LV_static_100k_nodes", "LV_deformed_cube_from_csv_100k.stl")
        out = "lv_reconstruction_results"
        
        # Surface RBF parameters
        surf_centres = 1000
        surf_sampling = "uniform"
        surf_overshoot = 3.0
        
        # Volume RBF parameters
        vol_centres_coarse = 500
        vol_centres_fine = 1500
        interior_points = 2000
        
        # RBF parameters
        sigma = "auto"
        r_multiplier_surf = 1.5
        r_multiplier_coarse = 3.0
        r_multiplier_fine = 1.5
        
        # Material parameters (Pa)
        E = 50000.0
        nu = 0.45
        # Optimization
        n_iter = 2000
        lr0 = 5e-4
        lrF = 1e-6
        
        # Loss weights
        alpha = 1000.0       # Surface boundary weight
        beta = 1e-6          # Regularization weight
        gamma = 10.0         # Incompressibility
        epsilon = 10.0       # Hyperelasticity
        delta = 1000.0       # Bottom boundary weight
        
        # System
        device = "cuda"
        seed = 234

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
    
    Vref = np.asarray(mesh_ref.vertices)
    Vdef = np.asarray(mesh_def.vertices)

    # ------------------------------------------------------------------------
    # 1. SCALE GEOMETRY (Meters -> Millimeters)
    # ------------------------------------------------------------------------
    if Vref[:, 2].max() < 1.0:
        scale_factor = 1000.0
        print(f"\n[info] Scaling geometry by {scale_factor}x (m -> mm)...", flush=True)
        
        Vref = Vref * scale_factor
        Vdef = Vdef * scale_factor
        mesh_ref.vertices = mesh_ref.vertices * scale_factor
        mesh_def.vertices = mesh_def.vertices * scale_factor
        
        print(f"[info] Z range: [{Vref[:, 2].min():.2f}, {Vref[:, 2].max():.2f}] mm", flush=True)
    else:
        print(f"\n[info] Geometry in millimeters (Z_max={Vref[:, 2].max():.2f}mm)", flush=True)

    D_np = Vdef - Vref
    rng = np.random.default_rng(args.seed)
    
    # ------------------------------------------------------------------------
    # 2. CLASSIFY SURFACES
    # ------------------------------------------------------------------------
    print('\n=== STEP 1: Surface Classification ===', flush=True)
    surface_classification = classify_lv_surfaces(mesh_ref, z_tolerance=0.5)
    
    inner_wall_idx = surface_classification['inner_wall']
    outer_wall_idx = surface_classification['outer_wall']
    base_idx = surface_classification['base']
    
    # Save visualization
    save_individual_surfaces(mesh_ref, surface_classification, args.out)
    save_full_geometry_with_labels(mesh_ref, surface_classification, args.out)
    
    # Extract boundary data
    X_inner_np = Vref[inner_wall_idx]
    X_outer_np = Vref[outer_wall_idx]
    X_base_np = Vref[base_idx]
    
    u_inner_np = D_np[inner_wall_idx]
    u_outer_np = D_np[outer_wall_idx]
    
    # Compute normals for inner wall (for pressure BC)
    print("[info] Computing inner wall normals...", flush=True)
    normals_inner_np = mesh_ref.vertex_normals[inner_wall_idx]
    # Ensure normals point inward (negative radial direction for LV)
    # Check if normals point outward and flip if needed
    centroid = np.mean(X_inner_np, axis=0)
    radial = X_inner_np - centroid
    radial_norm = radial / (np.linalg.norm(radial, axis=1, keepdims=True) + 1e-8)
    dot_product = np.sum(normals_inner_np * radial_norm, axis=1)
    if np.mean(dot_product) > 0:  # Normals point outward
        normals_inner_np = -normals_inner_np
        print("[info] Flipped inner wall normals to point inward", flush=True)
    
    # ------------------------------------------------------------------------
    # 3. RBF SAMPLING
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
    
    save_rbf_visualization(C_surf_np, C_coarse_np, C_fine_np, args.out)
    
    # ------------------------------------------------------------------------
    # 4. CONVERT TO TORCH
    # ------------------------------------------------------------------------
    print('\n=== STEP 3: Preparing tensors ===', flush=True)
    
    # Combine all surface points for fitting
    X_surf_np = Vref
    u_surf_np = D_np
    
    X_surf = to_torch(X_surf_np, device)
    u_surf = to_torch(u_surf_np, device)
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
    
    print(f"[info] Sigma ranges: surf=[{sigma_surf.min().item():.3f}, {sigma_surf.max().item():.3f}], "
          f"coarse=[{sigma_coarse.min().item():.3f}, {sigma_coarse.max().item():.3f}], "
          f"fine=[{sigma_fine.min().item():.3f}, {sigma_fine.max().item():.3f}]")
    
    # ------------------------------------------------------------------------
    # 5. OPTIMIZATION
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
    # 6. EVALUATION
    # ------------------------------------------------------------------------
    print('\n=== STEP 5: Evaluation ===', flush=True)
    
    Vref_torch = to_torch(Vref, device)
    
    print("[info] Evaluating deformation and strain...", flush=True)
    u_pred, vm_strain = evaluate_hybrid_deformation_and_strain(
        Vref_torch, C_surf, C_coarse, C_fine,
        sigma_surf, sigma_coarse, sigma_fine,
        W_surf, W_coarse, W_fine,
        green=True, block=50000
    )
    
    u_pred_np = u_pred.cpu().numpy()
    vm_strain_np = vm_strain.cpu().numpy()
    
    # Compute errors
    error = np.linalg.norm(u_pred_np - D_np, axis=1)
    print(f"[info] Displacement error: mean={error.mean():.6f} mm, max={error.max():.6f} mm")
    
    # Compute errors by surface type
    if len(inner_wall_idx) > 0:
        error_inner = np.linalg.norm(u_pred_np[inner_wall_idx] - D_np[inner_wall_idx], axis=1)
        print(f"[info] Inner wall error: mean={error_inner.mean():.6f} mm, max={error_inner.max():.6f} mm")
    
    if len(outer_wall_idx) > 0:
        error_outer = np.linalg.norm(u_pred_np[outer_wall_idx] - D_np[outer_wall_idx], axis=1)
        print(f"[info] Outer wall error: mean={error_outer.mean():.6f} mm, max={error_outer.max():.6f} mm")
    
    if len(base_idx) > 0:
        error_base = np.linalg.norm(u_pred_np[base_idx] - D_np[base_idx], axis=1)
        print(f"[info] Base error: mean={error_base.mean():.6f} mm, max={error_base.max():.6f} mm")
    error_outer = np.linalg.norm(u_pred_np[outer_wall_idx] - D_np[outer_wall_idx], axis=1)
    error_base = np.linalg.norm(u_pred_np[base_idx] - D_np[base_idx], axis=1)
    
    print(f"[info] Inner wall error: mean={error_inner.mean():.6f} mm, max={error_inner.max():.6f} mm")
    print(f"[info] Outer wall error: mean={error_outer.mean():.6f} mm, max={error_outer.max():.6f} mm")
    print(f"[info] Base error: mean={error_base.mean():.6f} mm, max={error_base.max():.6f} mm")
    
    # ------------------------------------------------------------------------
    # 7. SAVE RESULTS
    # ------------------------------------------------------------------------
    print('\n=== STEP 6: Saving Results ===', flush=True)
    
    # Create label array
    labels = np.zeros(len(Vref), dtype=float)
    labels[inner_wall_idx] = 1
    labels[outer_wall_idx] = 2
    labels[base_idx] = 3
    
    data = {
        "Points:0": Vref[:, 0],
        "Points:1": Vref[:, 1],
        "Points:2": Vref[:, 2],
        "ux_gt": D_np[:, 0],
        "uy_gt": D_np[:, 1],
        "uz_gt": D_np[:, 2],
        "ux_pred": u_pred_np[:, 0],
        "uy_pred": u_pred_np[:, 1],
        "uz_pred": u_pred_np[:, 2],
        "error": error,
        "vm_strain": vm_strain_np,
        "surface_label": labels
    }
    
    csv_file = os.path.join(args.out, "lv_reconstruction.csv")
    vtp_file = os.path.join(args.out, "lv_reconstruction.vtp")
    
    df = pd.DataFrame(data)
    df.to_csv(csv_file, index=False)
    print(f"[info] Saved CSV: {csv_file}")
    
    csv_to_vtp_direct(data, vtp_file)
    print(f"[info] Saved VTP: {vtp_file}")
    
    print('\n=== RECONSTRUCTION COMPLETE ===', flush=True)
    print(f'Results saved to: {args.out}/', flush=True)
    print(f'  - lv_reconstruction.vtp (Main results)', flush=True)
    print(f'  - geometry_with_labels.vtp (Surface labels)', flush=True)
    print(f'  - rbf_centers_*.vtp (RBF centers)', flush=True)
    print('\n[DONE]', flush=True)

if __name__ == '__main__':
    main()
