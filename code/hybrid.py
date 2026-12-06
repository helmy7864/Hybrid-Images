"""Image filtering and hybrid image generation.

A hybrid image adds the low frequencies of one image to the high
frequencies of another. Seen up close the high-frequency image dominates;
from far away (or scaled down) only the low-frequency image is visible.

All functions work on float images with values in [0, 1], shaped (H, W)
for grayscale or (H, W, C) for colour. Use ``load_image`` to read a file
in that format.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage import img_as_ubyte, io
from skimage.transform import rescale


def load_image(path: str) -> np.ndarray:
    """Read an image as RGB float32 in [0, 1]."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_image(path: str, image: np.ndarray) -> None:
    """Save a float image in [0, 1] as an 8-bit file."""
    io.imsave(path, img_as_ubyte(np.clip(image, 0.0, 1.0)))


def filter_channel(channel: np.ndarray, kernel: np.ndarray, reflect_padding: bool = False) -> np.ndarray:
    """Convolve one 2-D channel with ``kernel``; the output has the same size.

    The kernel is flipped first, so this is a true convolution. Borders are
    zero-padded, or mirrored when ``reflect_padding`` is True.
    """
    kernel = np.flipud(np.fliplr(kernel))
    pad_r, pad_c = kernel.shape[0] // 2, kernel.shape[1] // 2
    mode = "reflect" if reflect_padding else "constant"
    padded = np.pad(channel, ((pad_r, pad_r), (pad_c, pad_c)), mode=mode)

    # Every (k x l) neighbourhood of the padded image, one per output pixel,
    # multiplied element-wise by the kernel and summed.
    windows = sliding_window_view(padded, kernel.shape)
    return np.einsum("ijkl,kl->ij", windows, kernel).astype(np.float32)


def my_imfilter(image: np.ndarray, kernel: np.ndarray, reflect_padding: bool = False) -> np.ndarray:
    """Filter a grayscale or colour image channel by channel.

    Raises ``ValueError`` if the kernel has an even dimension, because the
    output pixel would then have no centre.
    """
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(f"kernel dimensions must be odd, got {kernel.shape}")

    if image.ndim == 2:
        return filter_channel(image, kernel, reflect_padding)
    channels = [filter_channel(image[:, :, c], kernel, reflect_padding) for c in range(image.shape[2])]
    return np.dstack(channels)


def create_gaussian_filter(k_size: int, sigma: float) -> np.ndarray:
    """Square 2-D Gaussian kernel of side ``k_size``, normalised to sum to 1."""
    center = k_size // 2
    y, x = np.mgrid[-center:k_size - center, -center:k_size - center]
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


def gen_hybrid_image(image1: np.ndarray, image2: np.ndarray, cutoff_frequency: float, k_size: int | None = None):
    """Combine the low frequencies of ``image1`` with the high frequencies of ``image2``.

    ``cutoff_frequency`` is the standard deviation, in pixels, of the
    Gaussian blur that separates low from high frequencies. The kernel size
    defaults to about four standard deviations on each side.

    Returns ``(low_frequencies, high_frequencies, hybrid_image)``. The high
    frequencies are centred on zero, so add 0.5 before displaying them.
    """
    if image1.shape != image2.shape:
        raise ValueError(f"images must have the same shape, got {image1.shape} and {image2.shape}")
    if k_size is None:
        k_size = int(4 * cutoff_frequency) * 2 + 1

    kernel = create_gaussian_filter(k_size, cutoff_frequency)
    low_frequencies = my_imfilter(image1, kernel)
    high_frequencies = image2 - my_imfilter(image2, kernel)
    hybrid_image = np.clip(low_frequencies + high_frequencies, 0.0, 1.0)
    return low_frequencies, high_frequencies, hybrid_image


def vis_hybrid_image(hybrid_image: np.ndarray, scales: int = 7, scale_factor: float = 0.7, padding: int = 5) -> np.ndarray:
    """Show a hybrid image at shrinking sizes side by side, as if seen from further away."""
    height = hybrid_image.shape[0]
    n_colors = 1 if hybrid_image.ndim == 2 else hybrid_image.shape[2]
    channel_axis = None if hybrid_image.ndim == 2 else 2
    image = hybrid_image if hybrid_image.ndim == 3 else hybrid_image[:, :, None]

    output = image.copy()
    current = hybrid_image.copy()
    for _ in range(scales):
        current = rescale(current, scale_factor, mode="reflect", channel_axis=channel_axis).astype(np.float32)
        shown = current if current.ndim == 3 else current[:, :, None]
        gap = np.ones((height, padding, n_colors), dtype=np.float32)
        top = np.ones((height - shown.shape[0], shown.shape[1], n_colors), dtype=np.float32)
        output = np.hstack((output, gap, np.vstack((top, shown))))
    return output if hybrid_image.ndim == 3 else output[:, :, 0]
