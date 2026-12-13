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

    count_dice = keep + drop
    result = np.zeros(keep * (n - 1) + 1, dtype=np.uint64)

    for max_val in range(1, n + 1):
        f = max_val**count_dice - sum(
            math.comb(count_dice, count_max_dice)
            * (max_val - 1) ** (count_dice - count_max_dice)
            for count_max_dice in range(keep)
        )
        b = (max_val - 1) ** (drop + 1)

        for count_sub_max_dice in range(keep):
            if max_val == n and count_sub_max_dice > 0:
                break

            if count_sub_max_dice == 0:
                seq = np.ones(1, dtype=np.uint64)
            else:
                seq = _kdn(count_sub_max_dice, n - max_val)

            start = keep * (max_val - 1) + count_sub_max_dice
            result[start : start + len(seq)] += (
                math.comb(count_dice, count_sub_max_dice) * f * seq
            )

            if count_sub_max_dice + 1 < keep:
                f = (
                    f
                    + math.comb(
                        count_dice - count_sub_max_dice - 1,
                        keep - count_sub_max_dice - 1,
                    )
                    * b
                ) // max_val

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
