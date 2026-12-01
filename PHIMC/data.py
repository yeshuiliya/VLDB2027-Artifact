"""MATLAB data loading for aligned feature views."""

import os
from pathlib import Path
import h5py
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import MinMaxScaler

# A standalone copy can keep datasets locally. Inside PHMVC2, reuse its data.
_PACKAGE_DIR = Path(__file__).resolve().parent
_LOCAL_DATA_DIR = _PACKAGE_DIR / "inputs"
_DEFAULT_DATA_DIR = (
    _LOCAL_DATA_DIR
    if _LOCAL_DATA_DIR.is_dir()
    else _PACKAGE_DIR.parent / "datasets"
)
DATA_ROOT = os.environ.get("CIMVC_DATA_ROOT", str(_DEFAULT_DATA_DIR))


def _open_mat(file_path: str):
    """Open a ``.mat`` file, transparently supporting v7 and v7.3 (HDF5).

    Returns ``(mat, is_hdf5)`` where ``mat`` is a dict-like object and
    ``is_hdf5`` flags the column-major storage used by HDF5-backed files
    (MATLAB's native layout, which must be transposed to ``(N, dim)``).
    """
    try:
        return sio.loadmat(file_path), False
    except (NotImplementedError, ValueError):
        # v7.3 files are HDF5-backed and cannot be read by scipy.io; open
        # them with h5py instead. A plain ValueError ("Unknown mat file
        # type") from scipy also indicates a v7.3 (HDF5) file.
        return h5py.File(file_path, "r"), True


def _has_key(mat, key: str, is_hdf5: bool) -> bool:
    return key in mat


def _read_matrix(mat, key: str, is_hdf5: bool) -> np.ndarray:
    """Read a 2-D ``(N, dim)`` view matrix as float32."""
    arr = np.array(mat[key], dtype=np.float32)
    if is_hdf5:
        arr = arr.T  # undo MATLAB column-major storage
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _read_label(mat, is_hdf5: bool) -> np.ndarray:
    """Read and flatten an integer label vector (``Y`` / ``gnd`` / ``label``)."""
    for key in ("Y", "gnd", "label"):
        if _has_key(mat, key, is_hdf5):
            return np.array(mat[key]).reshape(-1).astype(np.int64)
    raise ValueError("No label field (Y/gnd/label) found in the .mat file")


def _count_views(mat, is_hdf5: bool) -> int:
    """Count contiguous ``X1, X2, ...`` view keys."""
    i = 1
    while _has_key(mat, f"X{i}", is_hdf5):
        i += 1
    return i - 1


def _resolve_path(name_or_path, data_root=None) -> str:
    """Resolve a dataset name or path to an absolute ``.mat`` file path."""
    data_root = data_root or DATA_ROOT
    p = str(name_or_path)
    if os.path.isfile(p):
        return p
    if not p.lower().endswith(".mat"):
        p = p + ".mat"
    if os.path.isfile(p):
        return p
    return os.path.join(data_root, p)


def load_generic_mat(name_or_path, data_root=None):
    """Return aligned views and their label vector from a MATLAB file."""
    path = _resolve_path(name_or_path, data_root)
    mat, is_hdf5 = _open_mat(path)
    try:
        v = _count_views(mat, is_hdf5)
        if v == 0:
            raise ValueError(f"No X1..Xn views found in {path}")
        x_list, scaler = [], MinMaxScaler()
        for i in range(1, v + 1):
            x_list.append(scaler.fit_transform(_read_matrix(mat, f"X{i}", is_hdf5)))
        label = _read_label(mat, is_hdf5)
        if label.min() == 1:
            label = label - 1
    finally:
        if is_hdf5:
            mat.close()
    return x_list, label


def list_datasets(data_root=None):
    """Return the sorted list of ``.mat`` files under ``data_root``."""
    data_root = data_root or DATA_ROOT
    if not os.path.isdir(data_root):
        return []
    return sorted(f for f in os.listdir(data_root) if f.lower().endswith(".mat"))
