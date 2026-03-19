"""
Extract soft cluster assignment vectors for each spot using S2Omics-style pipeline.

For each slide:
  1. Extract patch-level features using a pathology foundation model (UNI/Virchow)
  2. PCA dimensionality reduction (80 components)
  3. Fuzzy C-Means clustering -> soft assignment matrix u: (n_clusters, n_patches)
  4. Map patch-level soft assignments to MISO spot coordinates
  5. Save cluster_soft.npy: (n_spots, n_clusters)

Usage:
    python extract_cluster_prior.py \
        --slide_dir /path/to/slides \
        --feats_dir /path/to/processed \
        --output_dir /path/to/processed \
        --model_name uni \
        --n_clusters 15 \
        --device cuda
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from tqdm import tqdm

try:
    import skfuzzy as fuzz
except ImportError:
    raise ImportError("Install scikit-fuzzy: pip install scikit-fuzzy")

try:
    import openslide
except ImportError:
    raise ImportError("Install openslide-python: pip install openslide-python")


# ---------------------------------------------------------------------------
# Model factory (mirrors S2Omics p3_feature_extraction.py)
# ---------------------------------------------------------------------------

def create_model(model_name: str, device: str):
    """Load a pathology foundation model for feature extraction."""
    if model_name == "uni":
        import timm
        model = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
    elif model_name == "virchow":
        import timm
        model = timm.create_model(
            "hf-hub:paige-ai/Virchow",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        )
    elif model_name == "hoptimus":
        import timm
        model = timm.create_model(
            "hf-hub:bioptimus/H-optimus-0",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from: uni, virchow, hoptimus")

    model = model.eval().to(device)
    return model


def extract_patch_features(
    image: np.ndarray,
    model: torch.nn.Module,
    patch_size: int = 224,
    stride: int = 224,
    batch_size: int = 64,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract CLS token features for a grid of patches from an image.

    Returns
    -------
    features : np.ndarray
        (n_patches, feat_dim)
    grid_coords : np.ndarray
        (n_patches, 2) (row, col) indices in the patch grid
    """
    import torchvision.transforms as T

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    H, W = image.shape[:2]
    patches, coords = [], []

    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            patch = image[r:r + patch_size, c:c + patch_size]
            patches.append(transform(Image.fromarray(patch)))
            coords.append((r // stride, c // stride))

    if not patches:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, 2), dtype=np.int32)

    all_feats = []
    for i in range(0, len(patches), batch_size):
        batch = torch.stack(patches[i:i + batch_size]).to(device)
        with torch.no_grad():
            out = model.forward_features(batch)
            # CLS token
            if hasattr(out, "shape") and out.ndim == 3:
                feats = out[:, 0, :]
            else:
                feats = out
        all_feats.append(feats.cpu().float().numpy())

    features = np.concatenate(all_feats, axis=0)
    grid_coords = np.array(coords, dtype=np.int32)
    return features, grid_coords


# ---------------------------------------------------------------------------
# Coordinate mapping: MISO spot (x,y) -> patch grid (row, col)
# ---------------------------------------------------------------------------

def spot_coords_to_grid(
    spot_xy: np.ndarray,
    image_shape: tuple,
    patch_size: int,
    stride: int,
) -> np.ndarray:
    """Map MISO spot pixel coordinates to patch grid indices.

    Parameters
    ----------
    spot_xy : np.ndarray
        (n_spots, 2) pixel coordinates (x, y) from features.npy col 1,2.
    image_shape : tuple
        (H, W) of the H&E image used for feature extraction.
    patch_size : int
    stride : int

    Returns
    -------
    np.ndarray
        (n_spots, 2) (row, col) grid indices, clipped to valid range.
    """
    H, W = image_shape
    max_row = (H - patch_size) // stride
    max_col = (W - patch_size) // stride

    # x -> col, y -> row
    col = np.clip((spot_xy[:, 0] / stride).astype(int), 0, max_col)
    row = np.clip((spot_xy[:, 1] / stride).astype(int), 0, max_row)
    return np.stack([row, col], axis=1)


def grid_to_flat_index(grid_coords: np.ndarray, n_cols: int) -> np.ndarray:
    """Convert (row, col) grid coords to flat patch index."""
    return grid_coords[:, 0] * n_cols + grid_coords[:, 1]


# ---------------------------------------------------------------------------
# Main per-slide processing
# ---------------------------------------------------------------------------

def process_slide(
    slide_id: str,
    slide_path: Path,
    feats_dir: Path,
    output_dir: Path,
    model: torch.nn.Module,
    n_clusters: int,
    patch_size: int,
    stride: int,
    pca_components: int,
    device: str,
):
    out_path = output_dir / slide_id / "cluster_soft.npy"
    if out_path.exists():
        print(f"  Skipping {slide_id} (already exists)")
        return

    # Load H&E image
    try:
        slide = openslide.OpenSlide(str(slide_path))
        level = 0
        dims = slide.level_dimensions[level]
        image = np.array(slide.read_region((0, 0), level, dims).convert("RGB"))
    except Exception as e:
        print(f"  Failed to open slide {slide_path}: {e}")
        return

    # Load MISO spot coordinates (level, x, y) from features.npy
    feat_file = feats_dir / slide_id / "features.npy"
    if not feat_file.exists():
        print(f"  features.npy not found for {slide_id}, skipping")
        return
    features_raw = np.load(feat_file, mmap_mode="r")
    spot_xy = features_raw[:, 1:3].astype(np.float32)  # (n_spots, 2)
    n_spots = len(spot_xy)

    # Extract patch features
    print(f"  Extracting patch features for {slide_id}...")
    patch_feats, grid_coords = extract_patch_features(
        image, model, patch_size=patch_size, stride=stride, device=device
    )

    if len(patch_feats) == 0:
        print(f"  No patches extracted for {slide_id}, skipping")
        return

    # PCA
    n_comp = min(pca_components, patch_feats.shape[0], patch_feats.shape[1])
    pca = PCA(n_components=n_comp)
    patch_feats_pca = pca.fit_transform(patch_feats)  # (n_patches, n_comp)

    # FCM clustering -> soft assignments
    print(f"  Running FCM (k={n_clusters}) on {len(patch_feats_pca)} patches...")
    n_clust = min(n_clusters, len(patch_feats_pca))
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        patch_feats_pca.T,  # (n_comp, n_patches)
        c=n_clust,
        m=2,
        error=0.005,
        maxiter=1000,
        seed=42,
    )
    # u: (n_clusters, n_patches), each column sums to 1
    soft_assignments = u.T.astype(np.float32)  # (n_patches, n_clusters)

    # Map spot coordinates to patch grid indices
    H, W = image.shape[:2]
    n_cols = (W - patch_size) // stride + 1
    spot_grid = spot_coords_to_grid(spot_xy, (H, W), patch_size, stride)
    flat_idx = grid_to_flat_index(spot_grid, n_cols)
    flat_idx = np.clip(flat_idx, 0, len(soft_assignments) - 1)

    # Sample soft assignments for each spot
    cluster_soft = soft_assignments[flat_idx]  # (n_spots, n_clusters)

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, cluster_soft)
    print(f"  Saved cluster_soft.npy: {cluster_soft.shape} -> {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract soft cluster assignments for MISO spots")
    parser.add_argument("--slide_dir", type=str, required=True,
                        help="Directory containing slide files (svs/tif/etc)")
    parser.add_argument("--feats_dir", type=str, required=True,
                        help="MISO processed features directory (contains {slide_id}/features.npy)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory (saves {slide_id}/cluster_soft.npy)")
    parser.add_argument("--model_name", type=str, default="uni",
                        choices=["uni", "virchow", "hoptimus"],
                        help="Foundation model for feature extraction")
    parser.add_argument("--n_clusters", type=int, default=15)
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=224)
    parser.add_argument("--pca_components", type=int, default=80)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    slide_dir = Path(args.slide_dir)
    feats_dir = Path(args.feats_dir)
    output_dir = Path(args.output_dir)

    # Discover slides
    slide_exts = {".svs", ".tif", ".tiff", ".ndpi", ".scn", ".mrxs"}
    slide_files = {
        p.stem: p for p in slide_dir.iterdir()
        if p.suffix.lower() in slide_exts
    }

    # Only process slides that have MISO features
    slide_ids = [
        d.name for d in feats_dir.iterdir()
        if d.is_dir() and (d / "features.npy").exists()
    ]

    print(f"Found {len(slide_ids)} slides with MISO features")
    print(f"Loading model: {args.model_name}")
    model = create_model(args.model_name, args.device)

    for slide_id in tqdm(slide_ids, desc="Processing slides"):
        if slide_id not in slide_files:
            print(f"  Slide file not found for {slide_id}, skipping")
            continue
        print(f"\nProcessing: {slide_id}")
        process_slide(
            slide_id=slide_id,
            slide_path=slide_files[slide_id],
            feats_dir=feats_dir,
            output_dir=output_dir,
            model=model,
            n_clusters=args.n_clusters,
            patch_size=args.patch_size,
            stride=args.stride,
            pca_components=args.pca_components,
            device=args.device,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
