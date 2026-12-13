import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from dice import calc, calc_spline


@given(
    st.integers(min_value=1, max_value=10),
    st.integers(min_value=1, max_value=20),
)
def test_roll_kdn_matches_calc(k, n):
    result = calc_spline.roll_kdn(k, n)
    expt_result = calc.roll_k(calc.roll_1dn(n), k)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_droplow_km1_matches_calc(n, drop):
    result = calc_spline.roll_kdn_droplow_km1(n, drop)
    expt_result = calc.roll_k_droplow(calc.roll_1dn(n), 1, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_drophigh_km1_matches_calc(n, drop):
    result = calc_spline.roll_kdn_drophigh_km1(n, drop)
    expt_result = calc.roll_k_drophigh(calc.roll_1dn(n), 1, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_droplow_km2_matches_calc(n, drop):
    result = calc_spline.roll_kdn_droplow_km2(n, drop)
    expt_result = calc.roll_k_droplow(calc.roll_1dn(n), 2, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_drophigh_km2_matches_calc(n, drop):
    result = calc_spline.roll_kdn_drophigh_km2(n, drop)
    expt_result = calc.roll_k_drophigh(calc.roll_1dn(n), 2, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_droplow_matches_calc(n, keep, drop):
    result = calc_spline.roll_kdn_droplow(n, keep, drop)
    expt_result = calc.roll_k_droplow(calc.roll_1dn(n), keep, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=10),
    st.integers(min_value=1, max_value=10),
)
def test_roll_kdn_drophigh_matches_calc(n, keep, drop):
    result = calc_spline.roll_kdn_drophigh(n, keep, drop)
    expt_result = calc.roll_k_drophigh(calc.roll_1dn(n), keep, drop)

    assert np.all(result.seq == expt_result.seq)
    assert result.offset == expt_result.offset


@given(
    st.integers(min_value=1, max_value=5),
    st.lists(st.integers(min_value=-5, max_value=5), min_size=10, max_size=10),
)
def test_poly_inv(degree, values):
    values_convert = calc_spline._poly(values, degree)
    values_unconvert = calc_spline._poly_inv(values_convert, degree)

    assert np.all(values == values_unconvert)
