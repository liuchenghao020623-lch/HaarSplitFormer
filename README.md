# HaarSplitFormer

**Low-light image enhancement with separate decoders for local brightness and detail**

[Architecture](#architecture) · [Results](#results) · [Setup](#setup) · [Training and inference](#training-and-inference) · [Evaluation](#evaluation)

![Four low-light inputs above their enhanced outputs: bicycles, stadium seating, a church interior and a canal](comparison.jpg)

**LOL-v2.** The top row shows the inputs and the bottom row shows HaarSplitFormer outputs. The first two columns show real low-light photographs and the last two show synthetic examples. In the stadium, the individual seats become visible in the upper rows. In the church, the carving around the arches emerges from shadow.

<details>
<summary>Example filenames and inference settings</summary>

From left to right, the inputs are `low00714.png`, `low00775.png`, `r0708431at.png` and `r13073518t.png`. We used the detail models trained for 2,000 steps with seed 100 and automatic model selection. Each pair shows the same crop. Evaluation uses the full image at its original resolution.

</details>

## Architecture

HaarSplitFormer is a PyTorch model that restores fine detail while keeping the local brightness predicted by a pretrained [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer). Two decoders share an illumination-guided encoder. Both start from the same decoder weights and each predicts an RGB image.

![A shared encoder feeds two decoders. The inverse Haar transform combines the LL band from frozen decoder A with LH, HL and HH from trainable decoder B.](architecture.png)

**HaarSplitFormer overview.** The encoder supplies both decoders with the same features. Green marks the low-frequency band from the frozen decoder. Orange marks the detail bands from the trainable decoder. The lower panels show the attention unit and a worked example of block reconstruction.

For each channel in a 2 × 2 block, we keep the low-frequency coefficient from **A** and the three detail coefficients from **B**. In pixel space, this gives

```text
output = mean(A) + B - mean(B)
```

Subtracting the block mean from B makes its contribution sum to zero. This lets B change the contrast across an edge without shifting the block average before clipping. During detail fine-tuning, we freeze the encoder and A and update **265,405 of 1,871,106 parameters**. See [model.py](model.py) for the Haar transform and [test_model.py](test_model.py) for the reconstruction and gradient checks.

<details>
<summary>Illumination estimation and multiscale guidance</summary>

![The gain map modulates the input. Two strided convolutions build a three-level illumination pyramid.](illumination.png)

The estimator concatenates RGB with its channel mean. A pointwise convolution and a grouped convolution produce the features used to predict the gain map. The three illumination scales have 40, 80 and 160 channels.

</details>

<details>
<summary>Two-stage decoding and RGB reconstruction</summary>

![Two decoding stages receive skip features and illumination features at matching scales.](decoder.png)

Each stage upsamples its input and combines it with the corresponding encoder features. Only the full-resolution stage feeds the RGB residual head. The example shows the detail decoder.

</details>

<details>
<summary>Haar band selection with a numerical example</summary>

![A 2 × 2 block uses LL from A and LH, HL and HH from B to preserve a mean of 100.](haar.png)

For one channel, the selected coefficients in LL, LH, HL, HH order are (200, 8, 48, −8). The inverse transform yields (68, 124, 84, 124) in row-major order. Their mean is 100. These values illustrate the transform. See [model.py](model.py) for the basis and coefficient order.

</details>

The feature visualizations use `low00714.png` and the seed-100 model at step 2,000. The gain map shows the channel mean. Feature and residual maps show the root mean square across channels. Detail maps show mean absolute coefficients across channels. Each heatmap uses its own display range.

## Results

Each LOL-v2 subset contains 100 test pairs. We average each image's scores over seeds 100, 200 and 300, then average across images.

| LOL-v2 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | NIQE ↓ | BRISQUE ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Real | 22.814 | 0.845 | 0.165 | 0.155 | 3.867 | 12.933 |
| Synthetic | 25.689 | 0.931 | 0.059 | 0.068 | 4.064 | 13.321 |
| **Mean** | **24.251** | **0.888** | **0.112** | **0.111** | **3.965** | **13.127** |

<details>
<summary>Unpaired results on DICM, LIME, MEF, NPE and VV</summary>

| Dataset | Images | NIQE ↓ | BRISQUE ↓ |
|:--|--:|--:|--:|
| DICM | 69 | 3.909 | 15.052 |
| LIME | 10 | 3.866 | 12.057 |
| MEF | 17 | 3.521 | 11.224 |
| NPE | 8 | 4.075 | 15.389 |
| VV | 24 | 2.964 | 13.727 |
| **Macro average** | — | **3.667** | **13.490** |

We used seed 100 and weighted the five datasets equally. The selector chose the synthetic model for all 128 inputs.

</details>

Run `python summarize.py` to reproduce both tables from [scores.csv](scores.csv) using only the Python standard library. The 728 records cover 600 paired evaluations and 128 unpaired images. We evaluated the official test sets more than once during the study.

## Setup

```bash
git clone https://github.com/liuchenghao020623-lch/HaarSplitFormer.git
cd HaarSplitFormer
```

We used Python 3.10, PyTorch 2.5.1 and CUDA 12.1 on an NVIDIA RTX 4060 Ti. In a fresh Python environment, run

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests run without images or weights. For CPU use, install the matching CPU build of PyTorch and torchvision and pass `--device cpu` to the training and inference scripts.

### Data and pretrained models

Download [LOL-v2](https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view) and the [Retinexformer checkpoints](https://drive.google.com/drive/folders/1ynK5hfQachzc8y96ZumhkPPDXzHJwaQV). The five optional unpaired datasets follow the [BIMEF release](https://github.com/baidut/BIMEF). The repository contains the training code and evaluation records. To generate the HaarSplitFormer weights, run the training commands below.

```text
base/
  LOL_v2_real.pth
  LOL_v2_synthetic.pth
datasets/
  LOL-v2/
    lol-v2-real/{Train,Test}/{Low,Normal}/
    lol-v2-synthetic/{Train,Test}/{Low,Normal}/
  Unpaired_Test/{DICM,LIME,MEF,NPE,VV}/
```

Keep the original PNGs. Real pairs follow the naming pattern `lowNNNNN.png` and `normalNNNNN.png`. Synthetic pairs share a filename.

<details>
<summary>Data splits and integrity checks</summary>

[protocol.json](protocol.json) lists the files in each split, exclusions, image dimensions, decoded RGB hashes, crop schedule checksums and checkpoint hashes. After removing duplicate training content and exact matches to test images, we reserved 50 pairs per domain for validation. This left 549 real and 844 synthetic pairs for training. The 100 real test inputs share 43 distinct reference images.

</details>

## Training and inference

Fit the image selector once. Train one detail decoder for each domain, then enhance a single image.

```bash
python train.py router --data datasets/LOL-v2
python train.py real --data datasets/LOL-v2 --seed 100
python train.py synthetic --data datasets/LOL-v2 --seed 100
python infer.py datasets/LOL-v2/lol-v2-real/Test/Low/low00714.png runs/bicycles.png
```

By default, inference loads both models and uses statistics from the input image to select one for a single forward pass. If the domain is known, use `--domain real` or `--domain synthetic` to load just that model. For a quick test, train a single domain with `--steps 2` and pass the same step count and domain to `infer.py`.

Training writes to `runs/`. To change the directory, use `--out` for training and `--weights` for inference and evaluation. The `--base` option sets the location of the pretrained checkpoints.

<details>
<summary>Training settings and ablations</summary>

| Setting | Value |
|:--|:--|
| Optimizer | Adam, learning rate 1e-5 |
| Training budget | 2,000 updates, batch size 2 |
| Sampling | 4,000 aligned 128 × 128 crops, shuffled passes, flips and transposition |
| Objective | RGB L1 loss before output clipping |
| Gradient clipping | Global norm of 1 |

The loader caches the crops in host memory. Each seed has a fixed sampling schedule. The archived runs used CUDA graphs, so eager execution can give small numerical differences.

The selector uses 168 features from five 96 × 96 patches. We fit an OpenCV random forest on the training split with 256 trees, maximum depth 12, minimum sample count 4 and seed 100. It selects the synthetic model when at least half the trees vote for it. It classified 49 of 50 validation images correctly in each domain.

| Variant | Parameters updated | Output |
|:--|:--|:--|
| `detail` (default) | B only | LL from A, detail bands from B |
| `full` | Encoder and both decoders | Same Haar reconstruction |
| `phase` | B only | Top-left pixel of each 2 × 2 block from A, remaining pixels from B |
| `base` | Evaluation only | Original Retinexformer prediction |

For each trained variant, pass the same `--variant` to training and evaluation. These comparisons use the splits in `protocol.json`. The separate 128-pair architecture experiment used a different split.

</details>

## Evaluation

Evaluate the floating-point predictions directly. The scripts pad the bottom and right edges to multiples of eight with zeros, remove the padding and clip RGB values to [0, 1]. We use a single pass without test-time augmentation or brightness correction against the reference.

```bash
python evaluate.py --set real --data datasets/LOL-v2 --seed 100 --csv runs/real100.csv
python evaluate.py --set synthetic --data datasets/LOL-v2 --seed 100 --csv runs/synthetic100.csv
python verify.py runs/real100.csv --set real --seed 100
python verify.py runs/synthetic100.csv --set synthetic --seed 100
```

These commands compute RGB PSNR and SSIM. SSIM uses a Gaussian window with σ = 1.5 and population covariance. To reproduce the paired averages, repeat training and evaluation for seeds 200 and 300. Save a separate CSV for each run.

[verify.py](verify.py) checks image names, model selections and dataset means against the archived run for the specified seed. It compares means at three decimal places, prints the largest per-image difference for each metric and exits with a nonzero status on a failed check.

### Perceptual and no-reference metrics

Install the extra dependencies and obtain `niqe_utils.py` and `niqe_pris_params.npz` from [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet). Set `--niqe-dir` to their directory to enable all six metrics on paired data or NIQE and BRISQUE on unpaired data.

```bash
python -m pip install -r metrics.txt
python evaluate.py --set real --data datasets/LOL-v2 --seed 100 --niqe-dir ../HVI-CIDNet/loss --csv runs/real100_all.csv
python evaluate.py --set LIME --data datasets/Unpaired_Test --niqe-dir ../HVI-CIDNet/loss --csv runs/LIME.csv
python verify.py runs/LIME.csv --set LIME
```

LPIPS uses AlexNet and DISTS runs at native resolution. NIQE uses 8-bit luminance and BRISQUE uses 8-bit RGB. The evaluator checks the NIQE files before use. LPIPS, DISTS and BRISQUE may download model files on the first run.

## Acknowledgments and license

ChatGPT (OpenAI) assisted with English editing, figure layout code and reproducibility scripts. The activation maps were computed from the model outputs and intermediate tensors.

[retinexformer.py](retinexformer.py) adapts the [Retinexformer backbone](https://github.com/caiyuanhao1998/Retinexformer/blob/1e9a0efce4b306b6701b824768370ff26066c32a/basicsr/models/archs/RetinexFormer_arch.py) by Yuanhao Cai et al. Please cite *Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement* (ICCV 2023) when using the backbone.

The code is released under the [MIT license](LICENSE). The example inputs come from LOL-v2. Datasets, pretrained checkpoints and third-party evaluation assets retain their original terms.
