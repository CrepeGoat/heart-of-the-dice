import functools
import math
from typing import Iterable

import numpy as np

from dice.calc import SequenceWithOffset


def roll_kdn(k: int, n: int) -> SequenceWithOffset:
    return SequenceWithOffset(seq=_kdn(k, n).astype(np.uint64), offset=k)


def _kdn(k: int, n: int) -> np.array:
    coeffs = np.zeros(k * (n - 1) + 1, dtype=np.int64)

    kp1_choose_i_alt = np.array(
        [math.comb(k, i) for i in range(k + 1)],
        dtype=np.int64,
    )
    kp1_choose_i_alt[1::2] *= -1
    # Note: there are FEWER return values than coefficients; this is intentional
    coeffs[::n] = kp1_choose_i_alt[: len(coeffs[::n])]

    return _poly(coeffs, k)


def roll_kdn_drophigh_km1(k: int, n: int) -> SequenceWithOffset:
    result = roll_kdn_droplow_km1(k, n)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_droplow_km1(k: int, n: int) -> SequenceWithOffset:
    if k < 1:
        raise ValueError("k >= 1")
    return SequenceWithOffset(
        seq=np.array(list(_kdn_droplow_km1(k, n)), dtype=np.uint64),
        offset=1,
    )


def _kdn_droplow_km1(k: int, n: int) -> Iterable[int]:
    coeffs = np.zeros(n, dtype=np.int64)
    coeffs[:k] = np.array([_eulerian_number(k, i) for i in range(k)])[:n]

    return _poly(coeffs, k)


def roll_kdn_drophigh_km2(k: int, n: int) -> SequenceWithOffset:
    result = roll_kdn_droplow_km2(k, n)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_droplow_km2(k: int, n: int) -> SequenceWithOffset:
    if k < 2:
        raise ValueError("k >= 2")
    return SequenceWithOffset(seq=_kdn_droplow_km2(k, n), offset=2)


def _kdn_droplow_km2(k, n):
    if k == 2:
        raise NotImplementedError("TODO implement 2dn drop 2 case")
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
    return _poly(coeffs, k)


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
