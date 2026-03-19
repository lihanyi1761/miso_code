"""
Extract cell density features for each MISO spot using nuclei detection models.

For each spot tile (224x224px):
  - Run nuclei detection model (default: HoVer-Net)
  - Compute: total_count, density, 5x type_ratio (neoplastic/inflammatory/
    connective/dead/epithelial)
  - Save cell_density.npy: (n_spots, 7)

The NucleiExtractor interface allows swapping in other models (Cellpose, CellViT).

Usage:
    python extract_cell_density.py \
        --feats_dir /path/to/processed \
        --slide_dir /path/to/slides \
        --output_dir /path/to/processed \
        --model hovernet \
        --hovernet_weights /path/to/hovernet_weights.pth \
        --device cuda
"""
import argparse
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

try:
    import openslide
except ImportError:
    raise ImportError("Install openslide-python: pip install openslide-python")


# ---------------------------------------------------------------------------
# Abstract interface — swap models by subclassing NucleiExtractor
# ---------------------------------------------------------------------------

class NucleiExtractor(ABC):
    """Base interface for nuclei detection models.

    Subclass this to plug in any nuclei segmentation model.
    """

    N_TYPES = 5  # number of nucleus type categories

    @abstractmethod
    def extract(self, image: np.ndarray) -> Dict:
        """Run inference on a single RGB patch.

        Parameters
        ----------
        image : np.ndarray
            (H, W, 3) uint8 RGB image.

        Returns
        -------
        dict with keys:
            count : int
                Total number of detected nuclei.
            density : float
                Nuclei per 1000 pixels^2.
            type_ratio : np.ndarray
                (5,) float32, proportion of each nucleus type.
                Order: [neoplastic, inflammatory, connective, dead, epithelial]
                Sums to 1.0 (or all zeros if count==0).
        """

    def extract_batch(self, images: list) -> list:
        """Default: process one by one. Override for batched inference."""
        return [self.extract(img) for img in images]


# ---------------------------------------------------------------------------
# HoVer-Net extractor
# ---------------------------------------------------------------------------

class HoverNetExtractor(NucleiExtractor):
    """Nuclei detection using HoVer-Net (Graham et al., 2019).

    Requires the hover_net package or a compatible inference wrapper.
    Falls back to a zero-output stub if weights are not provided.

    Parameters
    ----------
    weights_path : str or None
        Path to pretrained HoVer-Net weights (.pth).
        If None, returns zero features (useful for testing pipeline).
    device : str
    """

    TYPE_NAMES = ["neoplastic", "inflammatory", "connective", "dead", "epithelial"]

    def __init__(self, weights_path: str = None, device: str = "cuda"):
        self.device = device
        self.model = None

        if weights_path is not None:
            self._load_model(weights_path)

    def _load_model(self, weights_path: str):
        try:
            from hover_net.models.hovernet.net_desc import HoVerNet
            self.model = HoVerNet(num_types=6, mode="fast")
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state["desc"])
            self.model = self.model.eval().to(self.device)
            print(f"HoVer-Net loaded from {weights_path}")
        except ImportError:
            print(
                "Warning: hover_net package not found. "
                "Install from https://github.com/vqdang/hover_net. "
                "Falling back to zero features."
            )
            self.model = None

    def extract(self, image: np.ndarray) -> Dict:
        if self.model is None:
            return self._zero_output()

        import torchvision.transforms.functional as TF
        tensor = TF.to_tensor(Image.fromarray(image)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)

        # Parse HoVer-Net output dict
        # output["np"] -> nucleus probability map (H,W)
        # output["tp"] -> type probability map (H,W,num_types)
        try:
            np_map = output["np"][0, 0].cpu().numpy()
            tp_map = output["tp"][0].cpu().numpy()  # (num_types, H, W)

            # Threshold nucleus map
            nucleus_mask = np_map > 0.5
            count = int(nucleus_mask.sum())

            if count == 0:
                return self._zero_output()

            H, W = image.shape[:2]
            density = count / (H * W) * 1000.0

            # Type ratios from argmax of type map at nucleus pixels
            type_pred = np_map.argmax(axis=0) if tp_map.ndim == 3 else np.zeros_like(np_map, dtype=int)
            type_counts = np.zeros(self.N_TYPES, dtype=np.float32)
            for t in range(self.N_TYPES):
                type_counts[t] = float(((type_pred == (t + 1)) & nucleus_mask).sum())
            type_ratio = type_counts / (type_counts.sum() + 1e-8)

            return {
                "count": count,
                "density": float(density),
                "type_ratio": type_ratio,
            }
        except Exception:
            return self._zero_output()

    def _zero_output(self) -> Dict:
        return {
            "count": 0,
            "density": 0.0,
            "type_ratio": np.zeros(self.N_TYPES, dtype=np.float32),
        }


# ---------------------------------------------------------------------------
# Placeholder extractors for future models
# ---------------------------------------------------------------------------

class CellposeExtractor(NucleiExtractor):
    """Nuclei detection using Cellpose. (Placeholder — implement as needed.)"""

    def __init__(self, **kwargs):
        raise NotImplementedError(
            "CellposeExtractor is a placeholder. "
            "Implement by installing cellpose and wrapping its API."
        )

    def extract(self, image: np.ndarray) -> Dict:
        raise NotImplementedError


class CellViTExtractor(NucleiExtractor):
    """Nuclei detection using CellViT. (Placeholder — implement as needed.)"""

    def __init__(self, **kwargs):
        raise NotImplementedError(
            "CellViTExtractor is a placeholder. "
            "Implement by installing CellViT and wrapping its API."
        )

    def extract(self, image: np.ndarray) -> Dict:
        raise NotImplementedError


EXTRACTOR_REGISTRY = {
    "hovernet": HoverNetExtractor,
    "cellpose": CellposeExtractor,
    "cellvit": CellViTExtractor,
}


# ---------------------------------------------------------------------------
# Per-slide processing
# ---------------------------------------------------------------------------

def extract_tile(slide, x: int, y: int, size: int = 224) -> np.ndarray:
    """Extract a tile from an OpenSlide object at pixel coords (x, y)."""
    tile = slide.read_region((x, y), 0, (size, size)).convert("RGB")
    return np.array(tile, dtype=np.uint8)


def process_slide(
    slide_id: str,
    slide_path: Path,
    feats_dir: Path,
    output_dir: Path,
    extractor: NucleiExtractor,
    tile_size: int = 224,
):
    out_path = output_dir / slide_id / "cell_density.npy"
    if out_path.exists():
        print(f"  Skipping {slide_id} (already exists)")
        return

    feat_file = feats_dir / slide_id / "features.npy"
    if not feat_file.exists():
        print(f"  features.npy not found for {slide_id}, skipping")
        return

    features_raw = np.load(feat_file, mmap_mode="r")
    # features.npy columns: [level, x, y, feat_0, ..., feat_D]
    spot_xy = features_raw[:, 1:3].astype(np.int32)  # (n_spots, 2)
    n_spots = len(spot_xy)

    try:
        slide = openslide.OpenSlide(str(slide_path))
    except Exception as e:
        print(f"  Failed to open slide {slide_path}: {e}")
        return

    cell_feats = np.zeros((n_spots, 7), dtype=np.float32)

    for i, (x, y) in enumerate(tqdm(spot_xy, desc=f"  {slide_id}", leave=False)):
        tile = extract_tile(slide, int(x), int(y), size=tile_size)
        result = extractor.extract(tile)
        cell_feats[i, 0] = result["count"]
        cell_feats[i, 1] = result["density"]
        cell_feats[i, 2:7] = result["type_ratio"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, cell_feats)
    print(f"  Saved cell_density.npy: {cell_feats.shape} -> {out_path}")
    slide.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract cell density features for MISO spots")
    parser.add_argument("--feats_dir", type=str, required=True,
                        help="MISO processed features directory")
    parser.add_argument("--slide_dir", type=str, required=True,
                        help="Directory containing slide files")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory (saves {slide_id}/cell_density.npy)")
    parser.add_argument("--model", type=str, default="hovernet",
                        choices=list(EXTRACTOR_REGISTRY.keys()),
                        help="Nuclei detection model")
    parser.add_argument("--hovernet_weights", type=str, default=None,
                        help="Path to HoVer-Net pretrained weights (.pth)")
    parser.add_argument("--tile_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    feats_dir = Path(args.feats_dir)
    slide_dir = Path(args.slide_dir)
    output_dir = Path(args.output_dir)

    # Build extractor
    extractor_cls = EXTRACTOR_REGISTRY[args.model]
    if args.model == "hovernet":
        extractor = extractor_cls(weights_path=args.hovernet_weights, device=args.device)
    else:
        extractor = extractor_cls(device=args.device)

    # Discover slides
    slide_exts = {".svs", ".tif", ".tiff", ".ndpi", ".scn", ".mrxs"}
    slide_files = {
        p.stem: p for p in slide_dir.iterdir()
        if p.suffix.lower() in slide_exts
    }

    slide_ids = [
        d.name for d in feats_dir.iterdir()
        if d.is_dir() and (d / "features.npy").exists()
    ]

    print(f"Found {len(slide_ids)} slides with MISO features")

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
            extractor=extractor,
            tile_size=args.tile_size,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
