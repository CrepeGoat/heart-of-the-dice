import functools
import math

import numpy as np

from dice import calc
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
    return _poly(coeffs, k)


def roll_kdn_droplow(n: int, keep: int, drop: int) -> SequenceWithOffset:
    result = roll_kdn_drophigh(n, keep, drop)
    result.seq = np.flip(result.seq)
    return result


def roll_kdn_drophigh(n: int, keep: int, drop: int) -> SequenceWithOffset:
    assert keep > 0
    assert drop > 0
    dice_count = keep + drop

    dp1 = [calc.roll_0()] + [calc.roll_1dn(0) for _ in range(dice_count)]
    dp2 = [calc.roll_1dn(0) for _ in range(dice_count + 1)]
    for max_val in range(1, n + 1):
        dp2, dp1 = dp1, dp2

        dp1[0] = calc.roll_0()
        for sub_dice_count in range(1, dice_count + 1):
            sub_drop = sub_dice_count - keep
            if sub_drop <= 0:
                dp1[sub_dice_count] = roll_kdn(sub_dice_count, max_val)
                continue

            dp1[sub_dice_count] = calc.roll_1dn(0)
            for sub_max_val_count in range(sub_dice_count + 1):
                keep_max = max(0, sub_max_val_count - sub_drop)

                dp1[sub_dice_count] = dp1[sub_dice_count].consolidate(
                    dp2[sub_dice_count - sub_max_val_count].bias_by(keep_max * max_val)
                    * math.comb(sub_dice_count, sub_max_val_count)
                )

    return dp1[-1]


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
