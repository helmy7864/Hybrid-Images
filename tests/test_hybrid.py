import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import convolve2d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from hybrid import create_gaussian_filter, gen_hybrid_image, my_imfilter, vis_hybrid_image  # noqa: E402

rng = np.random.default_rng(0)


def test_matches_scipy_convolution():
    image = rng.random((20, 30)).astype(np.float32)
    kernel = rng.random((5, 3)).astype(np.float32)
    expected = convolve2d(image, kernel, mode="same", boundary="fill")
    np.testing.assert_allclose(my_imfilter(image, kernel), expected, atol=1e-5)


def test_reflect_padding_matches_scipy():
    image = rng.random((15, 12)).astype(np.float32)
    kernel = rng.random((3, 5)).astype(np.float32)
    padded = np.pad(image, ((1, 1), (2, 2)), mode="reflect")
    expected = convolve2d(padded, kernel, mode="valid")
    np.testing.assert_allclose(my_imfilter(image, kernel, reflect_padding=True), expected, atol=1e-5)


def test_colour_image_filtered_per_channel():
    image = rng.random((10, 10, 3)).astype(np.float32)
    identity = np.zeros((3, 3), dtype=np.float32)
    identity[1, 1] = 1
    np.testing.assert_allclose(my_imfilter(image, identity), image)


def test_even_kernel_rejected():
    with pytest.raises(ValueError):
        my_imfilter(np.zeros((5, 5)), np.ones((2, 3)))


def test_gaussian_is_normalised_and_symmetric():
    kernel = create_gaussian_filter(9, 2.0)
    assert kernel.shape == (9, 9)
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(kernel, kernel.T)
    assert kernel.argmax() == 40  # peak in the centre


def test_hybrid_image_range_and_shape():
    a = rng.random((32, 32, 3)).astype(np.float32)
    b = rng.random((32, 32, 3)).astype(np.float32)
    low, high, hybrid = gen_hybrid_image(a, b, cutoff_frequency=2)
    assert low.shape == high.shape == hybrid.shape == a.shape
    assert hybrid.min() >= 0.0 and hybrid.max() <= 1.0
    assert abs(high.mean()) < 0.05  # high frequencies are centred on zero


def test_vis_hybrid_image_keeps_height():
    image = rng.random((40, 40, 3)).astype(np.float32)
    vis = vis_hybrid_image(image)
    assert vis.shape[0] == 40 and vis.shape[1] > 40
