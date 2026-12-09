"""Shared path resolution for the plotting scripts.

All plot/aggregator scripts in this directory read three locations from
environment variables, with defaults relative to the repository root.

  QADV_RESULTS_ROOT   — root of chain CSVs:
                          <ROOT>/<dataset_subdir>/cells/<dataset>_img<idx>/raw/*.csv
                        (default: ../results)
  QADV_LANDSCAPES      — root of the landscape HDF5 files written by
                          landscape_gen/ez_landscape.py; the density rho is read
                          from their metadata:
                          <LANDSCAPES>/<dataset_subdir>/img<idx>.h5
                        (default: ../landscapes)
  QADV_PLOT_OUT        — output directory for figures and intermediate CSVs.
                        (default: ../plots_output)
"""
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent  # repository root

RESULTS_ROOT     = Path(os.environ.get("QADV_RESULTS_ROOT",     str(_ROOT / "results")))
LANDSCAPES       = Path(os.environ.get("QADV_LANDSCAPES",       str(_ROOT / "landscapes")))
PLOT_OUT         = Path(os.environ.get("QADV_PLOT_OUT",         str(_ROOT / "plots_output")))


def landscape_rho(dataset_dir, img_idx):
    """Density rho = M / 2^n stored in the metadata of
    <LANDSCAPES>/<dataset_dir>/img<idx>.h5; None if the file is missing."""
    import h5py
    p = LANDSCAPES / dataset_dir / f"img{int(img_idx):04d}.h5"
    if not p.exists():
        return None
    with h5py.File(p, "r") as f:
        return float(f["metadata"].attrs["rho"])
