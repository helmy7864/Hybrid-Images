# Hybrid Images

[![Tests](https://github.com/helmy7864/Hybrid-Images/actions/workflows/tests.yml/badge.svg)](https://github.com/helmy7864/Hybrid-Images/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

Image filtering from scratch and **hybrid images**: optical illusions that show one picture up close and another from far away. A hybrid image adds the low frequencies (a Gaussian blur) of one image to the high frequencies (the image minus its blur) of another.

![Einstein and Marilyn at shrinking sizes](results/hybrid_einstein_marilyn_scales.jpg)

*Up close you see Einstein. As the image shrinks to the right, Marilyn Monroe appears.*

## Results

| Hybrid | Seen from further away |
|---|---|
| ![](results/hybrid_cat_dog.jpg) | ![](results/hybrid_cat_dog_scales.jpg) |
| ![](results/hybrid_bird_plane.jpg) | ![](results/hybrid_bird_plane_scales.jpg) |
| ![](results/hybrid_helmy_youssef.jpg) | ![](results/hybrid_helmy_youssef_scales.jpg) |

**Basic filters** on the cat image, all computed with our own convolution:

| Identity | Box blur | Sobel | Laplacian | High pass |
|---|---|---|---|---|
| ![](results/identity_image.jpg) | ![](results/blur_image.jpg) | ![](results/sobel_image.jpg) | ![](results/laplacian_image.jpg) | ![](results/high_pass_image.jpg) |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd code
jupyter notebook hybrid_images.ipynb     # regenerates everything in results/
```

Or from Python, inside `code/`:

```python
from hybrid import load_image, gen_hybrid_image, vis_hybrid_image, save_image

low, high, hybrid = gen_hybrid_image(load_image("../data/marilyn.bmp"),
                                     load_image("../data/einstein.bmp"),
                                     cutoff_frequency=4)
save_image("hybrid.jpg", vis_hybrid_image(hybrid))
```

`cutoff_frequency` is the standard deviation of the Gaussian blur in pixels. Raise it to keep less detail from the first image.

## How it works

1. **Convolution** (`my_imfilter`): flip the kernel, pad the image (zeros or mirrored borders), and sum the kernel times each neighbourhood. Colour images are filtered one channel at a time. Kernels with an even side are rejected.
2. **Gaussian kernel** (`create_gaussian_filter`): a square kernel normalised to sum to 1, so blurring keeps the image brightness.
3. **Hybrid** (`gen_hybrid_image`): `blur(image1) + (image2 − blur(image2))`, clipped to [0, 1].
4. **Visualisation** (`vis_hybrid_image`): the hybrid at shrinking sizes, to simulate viewing it from further away.

## Fixes in this version

- Images were filtered as 8-bit integers, so subtracting the blur wrapped around (for example 10 − 20 became 246) and the hybrids had noise. All maths now runs on floats in [0, 1].
- The Gaussian kernel was not normalised, which darkened the low-frequency image.
- A 5×5 kernel was used with a standard deviation of 7 pixels, which is almost a box filter. The kernel size now follows the standard deviation.
- Mirrored padding used the row offset for the columns, which broke non-square kernels.
- Errors inside the filter were printed and swallowed, returning `None`.
- The double pixel loop is replaced by a vectorised sliding window, which makes filtering much faster.
- Saved notebook outputs (10 MB) and `__pycache__` were removed from the repository.

## Project structure

```text
code/
  hybrid.py              filtering and hybrid image functions
  hybrid_images.ipynb    walkthrough that regenerates results/
data/                    input images
results/                 generated figures
tests/                   checks against SciPy's convolve2d
writeup/                 assignment questions and report (PDF)
```

## Tests

```bash
pytest -q
```

## Authors

Mohamed Helmy ElMalkh and Youssef Mahmoud Mohamed. Released under the [MIT license](LICENSE).
