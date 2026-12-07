# Conditional Frechet Inception Distance

[Michael Soloveitchik](https://github.com/Michael-Soloveitchik), Tzvi Diskin, Efrat Morin, [Ami Wiesel](https://www.cs.huji.ac.il/~amiw/)

The Hebrew University of Jerusalem

**[Paper (arXiv)](https://arxiv.org/abs/2103.11521)** | **[Original project page](https://michael-soloveitchik.github.io/CFID/)**

Official implementation of *Conditional Frechet Inception Distance* (arXiv,
2021), which introduces CFID.

<p align="center">
  <img src="docs/static/teaser.png" width="800" alt="Graphical models of the marginal, restricted and conditional distances">
  <br><em>The three distances compare the output y and the generated output ŷ through their marginals (FID), through independent inputs of the same distribution (RFID), or given the same input x (CFID).</em>
</p>

## Abstract

We consider distance functions between conditional distributions. We focus on
the Wasserstein metric and its Gaussian case known as the Frechet Inception
Distance (FID). We develop conditional versions of these metrics, analyze their
relations and provide a closed form solution to the conditional FID (CFID)
metric. We numerically compare the metrics in the context of performance
evaluation of modern conditional generative models. Our results show the
advantages of CFID compared to the classical FID and mean squared error (MSE)
measures. In contrast to FID, CFID is useful in identifying failures where
realistic outputs which are not related to their inputs are generated. On the
other hand, compared to MSE, CFID is useful in identifying failures where a
single realistic output is generated even though there is a diverse set of
equally probable outputs.

## The metric

Given embeddings of the inputs `x`, the true outputs `y` and the generated
outputs `ŷ`, with means `m` and (cross-)covariances `C`, CFID is the Frechet
distance between the conditional Gaussians of `y` and `ŷ` given `x`:

$$
\mathrm{CFID} = \|m_y - m_{\hat y}\|^2
+ \mathrm{Tr}\big[(C_{yx} - C_{\hat y x})\,C_{xx}^{-1}\,(C_{xy} - C_{x\hat y})\big]
+ \mathrm{Tr}\Big[C_{yy|x} + C_{\hat y\hat y|x} - 2\big(C_{yy|x}^{1/2}\,C_{\hat y\hat y|x}\,C_{yy|x}^{1/2}\big)^{1/2}\Big],
$$

with $C_{yy|x} = C_{yy} - C_{yx} C_{xx}^{-1} C_{xy}$, and likewise for $\hat y$.
It is implemented in TensorFlow in `src/metrics.py`:

```python
from src.metrics import cfid

d = cfid(y_true, y_predict, x_true)   # [N, k] embeddings of the outputs, the generated outputs and the inputs
```

The covariance estimator and an embedding function can be passed as arguments.

## Installation

```bash
git clone https://github.com/wiesel-lab/cfid.git
cd cfid
pip install -r requirements.txt
```

The original code was written for TensorFlow 2.4 on Windows.

## Reproducing the results

The repository holds the metric and part of the CelebA pipeline of the paper. No
script reproduces a figure or table on its own:

| Result in paper | In this repository |
|---|---|
| Table II (CelebA rotation, Pix2Pix vs. MUNIT) | the dataset (`data/build_rotation_celeba.py`), the training commands below (not for MUNIT), sampling from the trained models (`experiments/sample_trained_models.py`), their InceptionV3 activations (`experiments/embed_sampled_data.py`) and the metric. The step from the activations to the table is not included. |
| Figure 3, Tables III-V (Edges2Shoes with Augmented CycleGAN), Figure 6 | not included |

`experiments/notebooks/` holds two research notebooks: the closed-form FID, RFID
and CFID of bivariate Gaussians as the correlation changes, and covariance
estimators for the metrics.

**Training the models.** The paired and unpaired models were trained with the
authors' PyTorch code, cloned into `Models/`
([BicycleGAN](https://github.com/junyanz/BicycleGAN),
[Pix2Pix and CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)),
on `data/celeba_rotation`:

```bash
# BicycleGAN
python Models/BicycleGAN/train.py --model bicycle_gan --dataset_mode aligned --batch_size 64 --dataroot ./data/celeba_rotation --load_size 128 --crop_size 128 --display_winsize 128 --netD basic_128_multi --netD2 basic_128_multi --netG unet_128 --netE resnet_128 --name celeba --checkpoints_dir ./runs/BiCycleGAN/rotation --no_flip --save_latest_freq 4000 --update_html_freq 4000 --save_epoch_freq 20000 --display_freq 4000 --gan_mode lsgan --direction AtoB --nz 64
# Pix2Pix
python Models/Pix2Pix/train.py --model pix2pix --dataset_mode aligned --batch_size 64 --dataroot ./data/celeba_rotation --load_size 128 --crop_size 128 --display_winsize 128 --netD basic --netG unet_128 --name celeba --checkpoints_dir ./runs/Pix2Pix/rotation --no_flip --save_by_iter --update_html_freq 2000 --save_epoch_freq 20000 --display_freq 2000 --gan_mode lsgan --direction AtoB --save_latest_freq 2000
# CycleGAN
python Models/CycleGAN/train.py --model cycle_gan --dataset_mode unaligned --batch_size 64 --dataroot ./data/celeba_rotation --load_size 128 --crop_size 128 --display_winsize 128 --netD basic --netG unet_128 --name celeba --checkpoints_dir ./runs/CycleGAN/rotation --no_flip --save_by_iter --update_html_freq 2000 --save_epoch_freq 20000 --display_freq 2000 --gan_mode lsgan --direction AtoB --save_latest_freq 2000 --display_port 8099
```

`experiments/sample_trained_models.py` then runs each model's `test.py` on the
validation set into `results/`, and `experiments/embed_sampled_data.py` saves the
InceptionV3 activations of the generated images to `activations/`. The sampling
script calls `subprocess.run(..., shell=True)` with an argument list, which runs
as intended only on Windows.

## Data

CelebA, with rotation and inpainting tasks built from it; see
[data/README.md](data/README.md).

## Repository structure

```
src/
  metrics.py          CFID in TensorFlow
experiments/
  sample_trained_models.py   generates outputs of the trained models
  embed_sampled_data.py      InceptionV3 activations of the generated images
  notebooks/                 research notebooks
data/                 CelebA rotation and inpainting dataset builders
docs/                 project page (served via GitHub Pages)
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{soloveitchik2021conditional,
  title         = {Conditional Frechet Inception Distance},
  author        = {Soloveitchik, Michael and Diskin, Tzvi and Morin, Efrat and Wiesel, Ami},
  year          = {2021},
  eprint        = {2103.11521},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

This project is released under the BSD 2-Clause License. See [LICENSE](LICENSE).

*The code was written by Michael Soloveitchik. This repository follows the
original code release at
[Michael-Soloveitchik/CFID](https://github.com/Michael-Soloveitchik/CFID).
This research was funded by the Center for Interdisciplinary Data Science
Research (CIDR) at the Hebrew University of Jerusalem.*
