#!/usr/bin/env python
"""
Visualize PLY pointcloud and MeshGAT prediction in 3D.

This script:
1. Loads a saved PLY pointcloud file
2. Centralizes the pointcloud (subtracts centroid)
3. Runs MeshGAT to predict the mesh
4. Visualizes both pointcloud and mesh in 3D using Open3D or matplotlib

Usage:
    python visualize_ply_mesh.py <path_to_ply> [--config <config_yaml>]
    
Example:
    python visualize_ply_mesh.py output/pointcloud_20260127_174926.ply --config config.yaml
    
Requirements:
    pip install open3d  # Recommended
    # OR
    pip install matplotlib  # Fallback
"""

import argparse
import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch
import yaml

# Try to import visualization libraries
HAS_OPEN3D = False
HAS_MATPLOTLIB = False

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    pass

if not HAS_OPEN3D:
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        HAS_MATPLOTLIB = True
    except ImportError:
        pass

if not HAS_OPEN3D and not HAS_MATPLOTLIB:
    print("ERROR: Neither open3d nor matplotlib is available.")
    print("Please install one of them:")
    print("  pip install open3d    # Recommended for 3D visualization")
    print("  pip install matplotlib  # Alternative")
    sys.exit(1)


def load_ply(ply_path: str) -> np.ndarray:
    """Load a PLY file and return point coordinates.
    
    Args:
        ply_path: Path to the .ply file
        
    Returns:
        points: (N, 3) float32 numpy array
    """
    if HAS_OPEN3D:
        pcd = o3d.io.read_point_cloud(ply_path)
        points = np.asarray(pcd.points, dtype=np.float32)
    else:
        # Simple PLY parser for ASCII format
        points = []
        with open(ply_path, 'r') as f:
            header_ended = False
            vertex_count = 0
            for line in f:
                line = line.strip()
                if not header_ended:
                    if line.startswith('element vertex'):
                        vertex_count = int(line.split()[-1])
                    elif line == 'end_header':
                        header_ended = True
                else:
                    if len(points) < vertex_count:
                        parts = line.split()
                        if len(parts) >= 3:
                            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
        points = np.array(points, dtype=np.float32)
    
    print(f"Loaded {len(points)} points from {ply_path}")
    return points


def centralize_pointcloud(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract centroid from pointcloud.
    
    Args:
        points: (N, 3) pointcloud
        
    Returns:
        centered_points: (N, 3) centered pointcloud
        centroid: (3,) centroid vector
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    print(f"Centroid: [{centroid[0]:.4f}, {centroid[1]:.4f}, {centroid[2]:.4f}]")
    return centered, centroid


def resample_pointcloud(points: np.ndarray, target_num: int = 1024, method: str = "random") -> np.ndarray:
    """Resample pointcloud to target number of points.
    
    Args:
        points: (N, 3) input pointcloud
        target_num: Target number of points
        method: "random" or "fps" (farthest point sampling)
        
    Returns:
        resampled: (target_num, 3) resampled pointcloud
    """
    n_points = len(points)
    
    if n_points == 0:
        return np.zeros((target_num, 3), dtype=np.float32)
    
    if n_points == target_num:
        return points
    
    if n_points > target_num:
        # Downsample
        if method == "random":
            indices = np.random.choice(n_points, target_num, replace=False)
        else:
            # FPS
            indices = farthest_point_sampling(points, target_num)
        return points[indices]
    else:
        # Upsample by repeating
        repeat_factor = (target_num // n_points) + 1
        repeated = np.tile(points, (repeat_factor, 1))
        return repeated[:target_num]


def farthest_point_sampling(points: np.ndarray, num_samples: int) -> np.ndarray:
    """Farthest point sampling for downsampling pointcloud.
    
    Args:
        points: (N, 3) input points
        num_samples: Number of points to sample
        
    Returns:
        indices: (num_samples,) indices of sampled points
    """
    n_points = len(points)
    if num_samples >= n_points:
        return np.arange(n_points)
    
    sampled_indices = np.zeros(num_samples, dtype=np.int64)
    distances = np.full(n_points, np.inf)
    
    # Start with random point
    current = np.random.randint(0, n_points)
    
    for i in range(num_samples):
        sampled_indices[i] = current
        current_point = points[current]
        
        # Update distances
        dists = np.linalg.norm(points - current_point, axis=1)
        distances = np.minimum(distances, dists)
        
        # Select farthest point
        current = np.argmax(distances)
    
    return sampled_indices


def load_meshgat_model(config: dict, device: str = "cuda"):
    """Load MeshGAT model from config.
    
    Args:
        config: Config dict with meshgat settings
        device: Device to load model on
        
    Returns:
        model: Loaded MeshGAT model
        cfg: MeshGAT config
    """
    # Add external paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.abspath(os.path.join(script_dir, ".."))
    meshgat_path = os.path.join(workspace_root, "external", "mesh_gat")
    
    if meshgat_path not in sys.path:
        sys.path.insert(0, meshgat_path)
    
    from api import load_meshgat_model as load_model
    
    checkpoint = config['meshgat']['checkpoint']
    config_path = config['meshgat']['config']
    template = config['meshgat'].get('template')
    
    print(f"Loading MeshGAT from: {checkpoint}")
    model, cfg = load_model(
        checkpoint_path=checkpoint,
        config_path=config_path,
        template_path=template,
        device=device,
    )
    model.eval()
    print("MeshGAT loaded successfully")
    
    return model, cfg


def predict_mesh(model, cfg, pointcloud: np.ndarray, device: str = "cuda") -> Tuple[np.ndarray, np.ndarray]:
    """Run MeshGAT inference on pointcloud.
    
    Args:
        model: MeshGAT model
        cfg: MeshGAT config
        pointcloud: (N, 3) centered pointcloud
        device: Device
        
    Returns:
        vertices: (M, 3) predicted mesh vertices
        edges: (E, 2) edge indices
    """
    # Convert to torch tensor
    pcl_tensor = torch.from_numpy(pointcloud).float().to(device)
    
    # MeshGAT expects (1, N, 3) batch
    if pcl_tensor.dim() == 2:
        pcl_tensor = pcl_tensor.unsqueeze(0)
    
    # Inference
    with torch.no_grad():
        if cfg.input_type == "pointcloud":
            output = model({"points": pcl_tensor})
        elif cfg.input_type == "depth":
            output = model(pcl_tensor)
        else:
            raise ValueError(f"Unknown input_type: {cfg.input_type}")
    
    # Extract vertices
    if isinstance(output, dict):
        vertices = output['vertices']
    else:
        vertices = output
    
    if vertices.dim() == 3:
        vertices = vertices.squeeze(0)
    
    mesh_vertices = vertices.cpu().numpy().astype(np.float32)
    
    # Get face indices from model template (for triangle mesh visualization)
    face_idx = model.template_info['face_idx']
    
    # Get edge indices from model template (derived from faces)
    edge_idx = model.template_edge_idx
    
    print(f"Predicted mesh: {len(mesh_vertices)} vertices, {len(face_idx)} faces, {len(edge_idx)} edges")
    print(f"  Face idx shape: {face_idx.shape}")
    print(f"  Edge idx shape: {edge_idx.shape}")
    
    return mesh_vertices, face_idx, edge_idx


def create_mesh_lineset(vertices: np.ndarray, edges: np.ndarray, color: list = [0.8, 0.2, 0.2]) -> o3d.geometry.LineSet:
    """Create an Open3D LineSet from mesh vertices and edges.
    
    Args:
        vertices: (M, 3) mesh vertices
        edges: (E, 2) edge indices
        color: RGB color [0-1]
        
    Returns:
        lineset: Open3D LineSet
    """
    lineset = o3d.geometry.LineSet()
    lineset.points = o3d.utility.Vector3dVector(vertices)
    lineset.lines = o3d.utility.Vector2iVector(edges)
    lineset.colors = o3d.utility.Vector3dVector([color] * len(edges))
    return lineset


def create_triangle_mesh(vertices: np.ndarray, faces: np.ndarray, color: list = [0.8, 0.2, 0.2]) -> o3d.geometry.TriangleMesh:
    """Create an Open3D TriangleMesh from mesh vertices and faces.
    
    Args:
        vertices: (M, 3) mesh vertices
        faces: (F, 3) triangle face indices
        color: RGB color [0-1]
        
    Returns:
        mesh: Open3D TriangleMesh
    """
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh


def create_pointcloud_vis(points: np.ndarray, color: list = [0.2, 0.8, 0.2]) -> o3d.geometry.PointCloud:
    """Create an Open3D PointCloud for visualization.
    
    Args:
        points: (N, 3) point coordinates
        color: RGB color [0-1]
        
    Returns:
        pcd: Open3D PointCloud
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector([color] * len(points))
    return pcd


def visualize_3d_open3d(
    pointcloud: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_edges: np.ndarray,
    pcl_color: list = [0.2, 0.8, 0.2],
    mesh_color: list = [0.8, 0.2, 0.2],
    show_axes: bool = True,
    window_name: str = "PointCloud and Mesh Visualization",
):
    """Visualize pointcloud and mesh in 3D using Open3D."""
    geometries = []
    
    # Create pointcloud visualization
    pcd = create_pointcloud_vis(pointcloud, pcl_color)
    geometries.append(pcd)
    
    # Create triangle mesh (proper face connectivity)
    if len(mesh_vertices) > 0 and len(mesh_faces) > 0:
        tri_mesh = create_triangle_mesh(mesh_vertices, mesh_faces, mesh_color)
        geometries.append(tri_mesh)
        
        # Also create wireframe from edges
        lineset = create_mesh_lineset(mesh_vertices, mesh_edges, [0.0, 0.0, 0.0])  # Black wireframe
        geometries.append(lineset)
    
    # Add coordinate axes
    if show_axes:
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        geometries.append(axes)
    
    # Visualize
    print("\n=== 3D Visualization Controls ===")
    print("  Left mouse: Rotate")
    print("  Middle mouse: Pan")
    print("  Scroll: Zoom")
    print("  R: Reset view")
    print("  Q: Quit")
    print("  P: Take screenshot")
    print("=================================\n")
    
    o3d.visualization.draw_geometries(
        geometries,
        window_name=window_name,
        width=1280,
        height=720,
        point_show_normal=False,
    )


def visualize_3d_matplotlib(
    pointcloud: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_edges: np.ndarray,
    pcl_color: list = [0.2, 0.8, 0.2],
    mesh_color: list = [0.8, 0.2, 0.2],
    show_axes: bool = True,
    window_name: str = "PointCloud and Mesh Visualization",
):
    """Visualize pointcloud and mesh in 3D using matplotlib."""
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(window_name)
    
    # Subplot 1: Pointcloud only
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.set_title("Input PointCloud")
    ax1.scatter(
        pointcloud[:, 0], pointcloud[:, 1], pointcloud[:, 2],
        c=[pcl_color], s=1, alpha=0.6
    )
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Subplot 2: Mesh only
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.set_title("Predicted Mesh")
    if len(mesh_vertices) > 0 and len(mesh_edges) > 0:
        # Draw mesh vertices
        ax2.scatter(
            mesh_vertices[:, 0], mesh_vertices[:, 1], mesh_vertices[:, 2],
            c=[mesh_color], s=20, alpha=1.0
        )
        # Draw mesh edges
        lines = []
        for edge in mesh_edges:
            p1 = mesh_vertices[edge[0]]
            p2 = mesh_vertices[edge[1]]
            lines.append([p1, p2])
        lc = Line3DCollection(lines, colors=[mesh_color], linewidths=0.5, alpha=0.7)
        ax2.add_collection3d(lc)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Subplot 3: Both overlaid
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.set_title("Overlay")
    # Draw pointcloud
    ax3.scatter(
        pointcloud[:, 0], pointcloud[:, 1], pointcloud[:, 2],
        c=[pcl_color], s=1, alpha=0.4, label='PointCloud'
    )
    # Draw mesh
    if len(mesh_vertices) > 0 and len(mesh_edges) > 0:
        ax3.scatter(
            mesh_vertices[:, 0], mesh_vertices[:, 1], mesh_vertices[:, 2],
            c=[mesh_color], s=20, alpha=1.0, label='Mesh Vertices'
        )
        lines = []
        for edge in mesh_edges:
            p1 = mesh_vertices[edge[0]]
            p2 = mesh_vertices[edge[1]]
            lines.append([p1, p2])
        lc = Line3DCollection(lines, colors=[mesh_color], linewidths=0.5, alpha=0.7)
        ax3.add_collection3d(lc)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.legend()
    
    # Set equal aspect ratio for all plots
    for ax in [ax1, ax2, ax3]:
        # Get data limits
        all_points = np.vstack([pointcloud, mesh_vertices]) if len(mesh_vertices) > 0 else pointcloud
        max_range = np.array([
            all_points[:, 0].max() - all_points[:, 0].min(),
            all_points[:, 1].max() - all_points[:, 1].min(),
            all_points[:, 2].max() - all_points[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
        mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
        mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    print("\n=== Matplotlib 3D Visualization ===")
    print("  Left mouse: Rotate")
    print("  Right mouse: Zoom")
    print("  Close window to exit")
    print("===================================\n")
    plt.show()


def visualize_3d(
    pointcloud: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_edges: np.ndarray,
    pcl_color: list = [0.2, 0.8, 0.2],
    mesh_color: list = [0.8, 0.2, 0.2],
    show_axes: bool = True,
    window_name: str = "PointCloud and Mesh Visualization",
):
    """Visualize pointcloud and mesh in 3D.
    
    Uses Open3D if available, otherwise falls back to matplotlib.
    """
    if HAS_OPEN3D:
        visualize_3d_open3d(
            pointcloud, mesh_vertices, mesh_faces, mesh_edges,
            pcl_color, mesh_color, show_axes, window_name
        )
    else:
        visualize_3d_matplotlib(
            pointcloud, mesh_vertices, mesh_faces, mesh_edges,
            pcl_color, mesh_color, show_axes, window_name
        )


def main():
    parser = argparse.ArgumentParser(description="Visualize PLY pointcloud and MeshGAT prediction in 3D")
    parser.add_argument("ply_path", type=str, help="Path to the .ply file")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--target-points", type=int, default=1024, help="Target number of points for resampling")
    parser.add_argument("--resample-method", type=str, default="random", choices=["random", "fps"], 
                        help="Resampling method")
    parser.add_argument("--pcl-color", type=float, nargs=3, default=[0.2, 0.8, 0.2], 
                        help="Pointcloud color (RGB 0-1)")
    parser.add_argument("--mesh-color", type=float, nargs=3, default=[0.8, 0.2, 0.2], 
                        help="Mesh color (RGB 0-1)")
    parser.add_argument("--no-axes", action="store_true", help="Hide coordinate axes")
    
    args = parser.parse_args()
    
    # Resolve paths relative to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    ply_path = args.ply_path
    if not os.path.isabs(ply_path):
        ply_path = os.path.join(script_dir, ply_path)
    
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(script_dir, config_path)
    
    # Check files exist
    if not os.path.exists(ply_path):
        print(f"Error: PLY file not found: {ply_path}")
        sys.exit(1)
    
    if not os.path.exists(config_path):
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    # Load config
    print(f"Loading config from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load PLY
    print(f"\n=== Loading PointCloud ===")
    points = load_ply(ply_path)
    
    # Centralize
    print(f"\n=== Centralizing PointCloud ===")
    points_centered, centroid = centralize_pointcloud(points)
    
    # Resample
    target_points = config.get('meshgat', {}).get('target_num_points', args.target_points)
    resample_method = config.get('processing', {}).get('resample_method', args.resample_method)
    
    print(f"\n=== Resampling PointCloud ===")
    print(f"  Original: {len(points_centered)} points")
    print(f"  Target: {target_points} points")
    print(f"  Method: {resample_method}")
    
    points_resampled = resample_pointcloud(points_centered, target_points, resample_method)
    print(f"  Resampled: {len(points_resampled)} points")

    points_resampled = points_resampled / 0.3
    
    # Load MeshGAT and predict
    print(f"\n=== Loading MeshGAT ===")
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    
    model, cfg = load_meshgat_model(config, device)
    
    print(f"\n=== Predicting Mesh ===")
    mesh_vertices, mesh_faces, mesh_edges = predict_mesh(model, cfg, points_resampled, device)
    
    # Print statistics
    print(f"\n=== Statistics ===")
    print(f"  Input PCL range:")
    print(f"    X: [{points_resampled[:, 0].min():.4f}, {points_resampled[:, 0].max():.4f}]")
    print(f"    Y: [{points_resampled[:, 1].min():.4f}, {points_resampled[:, 1].max():.4f}]")
    print(f"    Z: [{points_resampled[:, 2].min():.4f}, {points_resampled[:, 2].max():.4f}]")
    print(f"  Mesh range:")
    print(f"    X: [{mesh_vertices[:, 0].min():.4f}, {mesh_vertices[:, 0].max():.4f}]")
    print(f"    Y: [{mesh_vertices[:, 1].min():.4f}, {mesh_vertices[:, 1].max():.4f}]")
    print(f"    Z: [{mesh_vertices[:, 2].min():.4f}, {mesh_vertices[:, 2].max():.4f}]")
    
    # Visualize
    print(f"\n=== Launching 3D Visualization ===")
    visualize_3d(
        pointcloud=points_resampled,
        mesh_vertices=mesh_vertices,
        mesh_faces=mesh_faces,
        mesh_edges=mesh_edges,
        pcl_color=args.pcl_color,
        mesh_color=args.mesh_color,
        show_axes=not args.no_axes,
        window_name=f"PLY: {os.path.basename(ply_path)}",
    )
    
    print("Done.")


if __name__ == "__main__":
    main()