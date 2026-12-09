"""Bit layout of an encoded perturbation z (numpy).

Layout, least significant bit first: Morton(row, col) :: Gray(q_ch0) :: Gray(q_ch1) :: ...
Used by landscape_gen/ez_landscape.py and closed_loop/replay.py.
"""
import numpy as np

# CIFAR-10 per-channel normalization of the classifiers.
CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)



def _part1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & np.uint32(0x0000FFFF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x00FF00FF)
    x = (x | (x << np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = (x | (x << np.uint32(2))) & np.uint32(0x33333333)
    x = (x | (x << np.uint32(1))) & np.uint32(0x55555555)
    return x


def _compact1by1(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & np.uint32(0x55555555)
    x = (x | (x >> np.uint32(1))) & np.uint32(0x33333333)
    x = (x | (x >> np.uint32(2))) & np.uint32(0x0F0F0F0F)
    x = (x | (x >> np.uint32(4))) & np.uint32(0x00FF00FF)
    x = (x | (x >> np.uint32(8))) & np.uint32(0x0000FFFF)
    return x


def morton_encode(row: np.ndarray, col: np.ndarray) -> np.ndarray:
    return (_part1by1(row) << np.uint32(1)) | _part1by1(col)


def morton_decode(m: np.ndarray):
    m = m.astype(np.uint32)
    col = _compact1by1(m)
    row = _compact1by1(m >> np.uint32(1))
    return row, col


def gray_encode(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.uint32)
    return q ^ (q >> np.uint32(1))


def gray_decode(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.uint32)
    b = g ^ (g >> np.uint32(1))
    b = b ^ (b >> np.uint32(2))
    b = b ^ (b >> np.uint32(4))
    b = b ^ (b >> np.uint32(8))
    b = b ^ (b >> np.uint32(16))
    return b


def decode_state(z: np.ndarray, x_bits: int, y_bits: int, color_bits_per_channel):
    """Decode bit string z -> (row, col, q_levels).

    Layout (LSB → MSB): Morton(row=y, col=x) :: Gray(q_ch0) :: Gray(q_ch1) :: ...
    Constraint: Morton interleaving is symmetric, so x_bits == y_bits.
    """
    if x_bits != y_bits:
        raise NotImplementedError(
            f"Morton encoding currently requires x_bits == y_bits "
            f"(symmetric grid); got x_bits={x_bits}, y_bits={y_bits}."
        )
    n_spatial_bits = x_bits + y_bits
    side_bits = x_bits  # == y_bits
    z = z.astype(np.uint32)
    spatial = z & np.uint32((1 << n_spatial_bits) - 1)
    row, col = morton_decode(spatial)
    side_mask = np.uint32((1 << side_bits) - 1)
    row = row & side_mask
    col = col & side_mask
    q_levels = []
    shift = n_spatial_bits
    for cb in color_bits_per_channel:
        g = (z >> np.uint32(shift)) & np.uint32((1 << cb) - 1)
        q_levels.append(gray_decode(g))
        shift += cb
    return row, col, q_levels
