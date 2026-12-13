# Ultrasound Domain Adaptation using Frequency Domain Analysis

[![DOI](https://img.shields.io/badge/DOI-10.1109/IUS52206.2021.9593856-blue.svg)](https://doi.org/10.1109/IUS52206.2021.9593856)
[![arXiv](https://img.shields.io/badge/arXiv-2109.09969-b31b1b.svg)](https://arxiv.org/abs/2109.09969)

Code for the IUS 2021 paper [*"Ultrasound domain adaptation using frequency domain analysis"*](https://doi.org/10.1109/IUS52206.2021.9593856) ([arXiv](https://arxiv.org/abs/2109.09969)).

Fourier Domain Adaptation (FDA) gives a simulated ultrasound image the look of an *in vivo* one. It
replaces the magnitude of the low-frequency spectrum of the simulated image $I_s$ with that of the
*in vivo* image $I_t$ and keeps the phase of $I_s$. The output keeps the simulated structure but takes
on the *in vivo* image's gain, contrast and speckle texture.

With $\mathcal{F}_M$ and $\mathcal{F}_P$ the magnitude and phase of the 2-D Fourier transform, the
code implements Eqs. (5) and (6):

$$
M_\alpha(w,h) = \begin{cases} 1, & -\alpha < \frac{2w}{W} - 1 < \alpha,\ -\alpha < \frac{2h}{H} - 1 < \alpha \\ 0, & \text{otherwise} \end{cases}
$$

$$
I_{s\to t} = \mathcal{F}^{-1}\big(M_\alpha \cdot \mathcal{F}_M(I_t) + (1 - M_\alpha) \cdot \mathcal{F}_M(I_s),\ \mathcal{F}_P(I_s)\big)
$$

with $\alpha = 0.014$.

Eq. (6) can give values outside [0, 1], so the output must be mapped to [0, 1]:

- **Default:** clip to [0, 1]. This keeps the gain transferred from the target.
- **`--normalize`:** set negative values to 0 and divide by the maximum. This is how the results
  in the paper were obtained, but it partly undoes the transferred gain.

| Source (simulated) | Target (*in vivo*) | FDA result |
|:---:|:---:|:---:|
| ![source](examples/source-simulated.png) | ![target](examples/target-invivo.png) | ![result](examples/fda-result.png) |

## Repository contents

```
fda.py                              FDA implementation and command-line script
examples/source-simulated.png       example simulated image
examples/target-invivo.png          example in vivo image
examples/fda-result.png             output of `python fda.py`
examples/fda-result-normalized.png  output of `python fda.py --normalize`
```

## Installation

Requires Python 3.10 or newer. Clone the repository, then from its folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`matplotlib` is only needed for `--show`.

## Usage

```bash
# Run on the example images and save examples/fda-result.png
python fda.py

# Use your own images
python fda.py --source sim.png --target invivo.png --output out.png

# Change the window size, show the results and print image statistics
python fda.py --alpha 0.02 --show --verbose

# Divide the result by its maximum instead of clipping it to [0, 1]
python fda.py --normalize --output examples/fda-result-normalized.png
```

`--alpha` is $\alpha$ in Eq. (5): the half-width of the low-frequency window in normalized frequency
(from -1 to 1 along each axis), so the window covers a fraction $\alpha$ of the spectrum in each
direction. The default is `0.014`. The source and target images must
be the same size.

To use FDA from Python:

```python
from fda import fda, fda_source_to_target, load_grayscale

sim, invivo = load_grayscale("sim.png"), load_grayscale("invivo.png")
result = fda(sim, invivo, alpha=0.014)                # clipped to [0, 1]
norm = fda(sim, invivo, alpha=0.014, normalize=True)  # divided by its maximum
raw = fda_source_to_target(sim, invivo, 0.014)        # I_{s->t} exactly as in Eq. (6)
```

## Citation

> M. Sharifzadeh, A. K. Z. Tehrani, H. Benali, and H. Rivaz, "Ultrasound domain adaptation using
> frequency domain analysis," in *2021 IEEE International Ultrasonics Symposium (IUS)*, pp. 1–4,
> IEEE, 2021. doi: [10.1109/IUS52206.2021.9593856](https://doi.org/10.1109/IUS52206.2021.9593856)

```bibtex
@inproceedings{sharifzadeh2021ultrasound,
  title     = {Ultrasound domain adaptation using frequency domain analysis},
  author    = {Sharifzadeh, Mostafa and Tehrani, Ali K. Z. and Benali, Habib and Rivaz, Hassan},
  booktitle = {2021 IEEE International Ultrasonics Symposium (IUS)},
  pages     = {1--4},
  year      = {2021},
  organization = {IEEE},
  doi       = {10.1109/IUS52206.2021.9593856}
}
```
