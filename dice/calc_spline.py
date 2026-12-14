import functools
import math

import numpy as np

from dice.calc import SequenceWithOffset


def roll_kdn(k: int, n: int) -> SequenceWithOffset:
    return SequenceWithOffset(seq=_kdn(k, n), offset=k)


def _kdn(k: int, n: int) -> np.array:
    coeffs = np.zeros(k * (n - 1) + 1, dtype=np.int64)

    kp1_choose_i_alt = np.array(
        [math.comb(k, i) for i in range(k + 1)],
        dtype=np.int64,
    )
    kp1_choose_i_alt[1::2] *= -1
    # Note: there are FEWER return values than coefficients; this is intentional
    coeffs[::n] = kp1_choose_i_alt[: len(coeffs[::n])]

    return _poly(coeffs, k).astype(np.uint64)


def roll_kdn_drophigh_km1(n: int, drop: int) -> SequenceWithOffset:
    result = roll_kdn_droplow_km1(n, drop)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_droplow_km1(n: int, drop: int) -> SequenceWithOffset:
    return SequenceWithOffset(seq=_kdn_droplow_km1(n, drop), offset=1)


def _kdn_droplow_km1(n: int, drop: int) -> np.array:
    k = drop + 1
    coeffs = np.zeros(n, dtype=np.int64)
    coeffs[:k] = np.array([_eulerian_number(k, i) for i in range(k)])[:n]

    return _poly(coeffs, k)


def roll_kdn_drophigh_km2(n: int, drop: int) -> SequenceWithOffset:
    result = roll_kdn_droplow_km2(n, drop)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_droplow_km2(n: int, drop: int) -> SequenceWithOffset:
    return SequenceWithOffset(seq=_kdn_droplow_km2(n, drop), offset=2)


def _kdn_droplow_km2(n: int, drop: int):
    if drop == 0:
        raise NotImplementedError("TODO implement 2dn drop 2 case")
    k = drop + 2
    scaled_eulers_km1 = k * np.array(
        [_eulerian_number(k - 1, i) for i in range(k - 1)], dtype=np.int64
    )
    eulers_k = np.array([_eulerian_number(k, i) for i in range(k)], dtype=np.int64)

    abs_coeffs_init_raw = np.empty(2 * k - 1, dtype=np.int64)
    abs_coeffs_init_raw[0::2] = eulers_k
    abs_coeffs_init_raw[1::2] = -scaled_eulers_km1

    abs_coeffs_init = np.zeros(2 * n - 1, dtype=np.int64)
    abs_coeffs_init[: len(abs_coeffs_init_raw)] = abs_coeffs_init_raw[
        : len(abs_coeffs_init)
    ]

    coeffs = _poly(abs_coeffs_init, k)
    coeffs[1::2] *= -1
    coeffs[n : n + k - 1] -= scaled_eulers_km1[: n - 1]
    return _poly(coeffs, k).astype(np.uint64)


def roll_kdn_drophigh(n: int, keep: int, drop: int) -> SequenceWithOffset:
    result = roll_kdn_droplow(n, keep, drop)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_droplow(n: int, keep: int, drop: int) -> SequenceWithOffset:
    return SequenceWithOffset(seq=_kdn_droplow(n, keep, drop), offset=keep)


def _kdn_droplow(n: int, keep: int, drop: int) -> np.array:
    assert keep > 0
    assert drop > 0

    m = keep + drop
    size = keep * (n - 1) + 1

    result = np.zeros(size, dtype=object)

    for j in range(keep):
        # Increase the order of the accumulated spline.
        if j > 0:
            result[1:] -= result[:-1]

        # Coefficients of (1 - x)**j.
        coeffs = np.array(
            [(-1) ** r * math.comb(j, r) for r in range(j + 1)],
            dtype=object,
        )

        for v in range(1, n + 1):
            h = n - v

            if h == 0 and j > 0:
                continue

            # Same weight as in the second optimization.
            weight = math.comb(m, j) * sum(
                math.comb(m - j, r) * (v - 1) ** (m - j - r)
                for r in range(keep - j, m - j + 1)
            )

            # Add the sparse spline numerator.
            start = keep * (v - 1) + j
            indices = start + h * np.arange(j + 1)

            valid = indices < size
            result[indices[valid]] += weight * coeffs[valid]

    # Evaluate the combined spline.
    for _ in range(keep - 1):
        np.cumsum(result, out=result)

    return result


def _poly(coeffs, k):
    result = np.copy(coeffs)
    for _ in range(k):
        np.add.accumulate(result, out=result)
    return result


def _poly_inv(values, k):
    return np.diff(values, k, prepend=np.zeros(k, dtype=values.dtype))


@functools.lru_cache(maxsize=None)
def _eulerian_number(n, k):
    """
    Calculate the Eulerian number, A(n, k).

    see https://en.wikipedia.org/wiki/Eulerian_number
    """
    # if k > n // 2:
    #     return _eulerian_number(n, n - k)
    if n < 0:
        raise ValueError("n >= 0")
    if k == 0:
        return 1
    if k == n:
        return 0
    if k < 0 or k >= n:
        raise ValueError("k = 0, or 0 < k < n")

    return _eulerian_number(n - 1, k - 1) * (n - k) + _eulerian_number(n - 1, k) * (
        k + 1
    )
