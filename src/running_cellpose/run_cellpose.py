#!/usr/bin/env python3
"""
Run Cellpose segmentation on a directory of image tiles.

Usage
-----
python run_cellpose.py /path/to/tiles --gpu --model-type cyto3 \
    --channels 0 0 --flow-threshold 0.4 --cellprob-threshold 0.0
"""

import argparse
import sys
import os
from pathlib import Path

os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = "/mnt/lustre/groups/claassen/shared/MACSIMA_segmentation/cellpose/models"

import numpy as np
import tifffile
from cellpose import models
import torch


def main(
    path_to_tiles: str,
    gpu: bool,
    model_type: str,
    channels: list[int],
    diameter: float | None,
    flow_threshold: float,
    cellprob_threshold: float,
) -> None:
    """
    Run Cellpose segmentation on all tile_r*_c*.tif files in a directory.

    Parameters
    ----------
    path_to_tiles : str
        Path to the directory containing tiles named tile_r*_c*.tif.
    gpu : bool
        Whether to run inference on GPU.
    model_type : str
        Cellpose model type (e.g. 'cyto3', 'nuclei', 'cyto2').
    channels : list[int]
        Two-element list specifying [cytoplasm_channel, nucleus_channel].
        Use [0, 0] for grayscale input.
    diameter : float or None
        Expected cell diameter in pixels. Pass None for automatic estimation.
    flow_threshold : float
        Flow error threshold for cell acceptance (default: 0.4).
    cellprob_threshold : float
        Cell probability threshold (default: 0.0).
    """
    tiles_dir = Path(path_to_tiles)

    if not tiles_dir.exists():
        print(f"Error: path does not exist: {tiles_dir}", file=sys.stderr)
        sys.exit(1)
    if not tiles_dir.is_dir():
        print(f"Error: path is not a directory: {tiles_dir}", file=sys.stderr)
        sys.exit(1)

    tile_paths = sorted(tiles_dir.glob("tile_r*_c*.tif"))
    if not tile_paths:
        print(f"Error: no tiles matching 'tile_r*_c*.tif' found in {tiles_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(tile_paths)} tile(s) in {tiles_dir}")
    print(f"Model : {model_type} | GPU: {gpu} | Diameter: {diameter}")

    model = models.Cellpose(gpu=gpu, model_type=model_type)

    for tile_path in tile_paths:
        print(f"  Processing {tile_path.name} ...", end=" ", flush=True)
        try:
            img = tifffile.imread(tile_path)
        except Exception as exc:
            print(f"\n  Warning: could not read {tile_path.name} — {exc}", file=sys.stderr)
            continue

        try:
            masks, flows, styles, diams = model.eval(
                img,
                channels=channels,
                diameter=diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
            )
        except Exception as exc:
            print(f"\n  Warning: Cellpose failed on {tile_path.name} — {exc}", file=sys.stderr)
            continue

        mask_path = tile_path.parent / f"{tile_path.stem}_cp_masks.tif"
        tifffile.imwrite(mask_path, masks.astype(np.uint32))
        print(f"done → {mask_path.name}  (estimated diameter: {diams:.1f} px)")
        torch.cuda.empty_cache()

    print("Segmentation complete.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch Cellpose segmentation on image tiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "path_to_tiles",
        type=str,
        help="Directory containing tiles named tile_r*_c*.tif.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Run inference on GPU (requires CUDA-enabled PyTorch).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="cyto3",
        help="Cellpose model type (e.g. cyto3, nuclei, cyto2).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        nargs=2,
        default=[0, 0],
        metavar=("CYTO", "NUCLEUS"),
        help=(
            "Two channel indices: [cytoplasm, nucleus]. "
            "Use 0 0 for grayscale. "
            "Use 1 2 for RGB where R=cyto and G=nucleus."
        ),
    )
    parser.add_argument(
        "--diameter",
        type=float,
        default=None,
        help="Expected cell diameter in pixels. Omit for automatic estimation.",
    )
    parser.add_argument(
        "--flow-threshold",
        type=float,
        default=0.4,
        help="Flow error threshold; increase to accept more cells.",
    )
    parser.add_argument(
        "--cellprob-threshold",
        type=float,
        default=0.0,
        help="Cell probability threshold; decrease to include dimmer cells.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        path_to_tiles=args.path_to_tiles,
        gpu=args.gpu,
        model_type=args.model_type,
        channels=args.channels,
        diameter=args.diameter,
        flow_threshold=args.flow_threshold,
        cellprob_threshold=args.cellprob_threshold,
    )