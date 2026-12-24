# HaarSplitFormer

**Separating local brightness and detail for low-light image enhancement**

This repository contains the PyTorch implementation of HaarSplitFormer, the LOL-v2 training protocol and per-image evaluation records. The model shares an illumination-guided encoder between two decoders. Both start from the same pretrained [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) checkpoint.

For each channel of an aligned 2 × 2 block, decoder A provides the low-frequency Haar coefficient and decoder B provides the three directional coefficients. In pixel space the reconstruction is

```text
output = mean(A) + B - mean(B)
```

The means are taken within each block. Freezing the encoder and decoder A preserves the block mean before clipping. Gradients for B sum to zero within each block. The detail variant updates 265,405 of 1,871,106 parameters.

## Quick start

Use Python 3.10. Install a PyTorch build appropriate for your system. The reference runs used PyTorch 2.5.1 with CUDA 12.1 on an NVIDIA RTX 4060 Ti. For example, in a fresh environment:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest -v
python summarize.py
```

The tests check reconstruction, gradient projections, initialization, trainable parameter count, input statistics, split disjointness and all six sampling schedules. They do not require weights or images. The summary reads the archived scores with the Python standard library. It does not run inference.

## Data and initialization

Obtain [LOL-v2](https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view) and [pretrained checkpoints](https://drive.google.com/drive/folders/1ynK5hfQachzc8y96ZumhkPPDXzHJwaQV) from the [Retinexformer project](https://github.com/caiyuanhao1998/Retinexformer). Follow the respective terms of use. Arrange or rename the files as follows. Paths below are relative to the repository root.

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

Braces denote separate directories. For real pairs, lowNNNNN.png maps to normalNNNNN.png. Synthetic pairs have identical filenames. Use the original PNGs. The optional unpaired collections follow the [BIMEF release](https://github.com/baidut/BIMEF).

`protocol.json` contains the ordered split lists, excluded filenames, decoded RGB fingerprints, image sizes, sampling checksums and required base checkpoint hashes. The split excludes duplicated training content and exact matches to the official test images. Fifty pairs per domain are held out for validation, leaving 549 real and 844 synthetic training pairs. The official test subsets each contain 100 images. The real subset has 43 distinct reference images.

## Train and enhance

Fit the selector once, then train both detail decoders for the same seed:

```bash
python train.py router --data datasets/LOL-v2
python train.py real --data datasets/LOL-v2 --seed 100
python train.py synthetic --data datasets/LOL-v2 --seed 100
python infer.py datasets/LOL-v2/lol-v2-real/Test/Low/low00690.png runs/example.png
```

By default these commands read `base/` and write to `runs/`. Training accepts `--out`, and inference and evaluation accept `--weights`. Use `--base` to change the checkpoint directory. A fixed `--domain real` or `--domain synthetic` bypasses the selector and loads only one model. The default `--domain auto` loads both, selects one from the input pixels and performs a single forward pass. Use `--device cpu` for CPU execution.

- The selector is an OpenCV random forest with 256 trees, depth limit 12, minimum sample count 4 and seed 100. Five 96 × 96 patches provide a 168-dimensional feature vector. At least half the votes must favor the synthetic model to select it. The selector uses the training split only. Validation accuracy was 49/50 per domain.
- Each training run uses 4,000 aligned 128 × 128 crops in shuffled passes, with flips and transposition. Adam takes 2,000 steps at a learning rate of 0.00001 with batch size two. The loss is RGB L1 before clipping, with the global gradient norm capped at one. The final step is fixed in advance. The loader caches the selected crops in host memory.
- To run a short integration test, pass `--steps 2` to training and inference and use the corresponding fixed domain. Short checkpoints are named separately.
- Repeat the two decoder training commands for seeds 200 and 300 to reproduce the paired averages. Each seed changes the sampling schedule. Small numerical differences are possible between eager execution here and the CUDA graph runs used for the archived records.
- `--variant phase` assigns the top-left pixel to A and the other three to B, updating only B. `--variant full` updates both decoders and the encoder with Haar allocation. `--variant base` at evaluation loads the original checkpoint. These controls use the main training split. The separate 128-pair architecture study uses a different protocol.

## Evaluation

Use the floating-point model output directly for evaluation. Inference pads the right and bottom edges with zeros to multiples of eight, removes the padding and clips to [0, 1]. No target-based brightness adjustment or test-time augmentation is applied.

```bash
python evaluate.py --set real --data datasets/LOL-v2 --seed 100 --csv runs/real100.csv
python evaluate.py --set synthetic --data datasets/LOL-v2 --seed 100 --csv runs/synthetic100.csv
```

These commands compute RGB PSNR and SSIM with a Gaussian window (sigma 1.5, population covariance). For the other four metrics, install the additional dependencies and obtain the original [HVI-CIDNet NIQE implementation](https://github.com/Fediory/HVI-CIDNet). Pass the folder containing `niqe_utils.py` and `niqe_pris_params.npz`. The evaluator verifies both files before loading the module. LPIPS, DISTS and BRISQUE may download their pretrained evaluation assets on first use.

```bash
python -m pip install -r metrics.txt
python evaluate.py --set real --data datasets/LOL-v2 --niqe-dir ../HVI-CIDNet/loss --csv runs/real100_all.csv
python evaluate.py --set LIME --data datasets/Unpaired_Test --niqe-dir ../HVI-CIDNet/loss --csv runs/LIME.csv
```

LPIPS uses AlexNet. DISTS uses native resolution. NIQE uses 8-bit luminance and BRISQUE uses 8-bit RGB. The five unpaired collections use seed 100. Replace LIME with DICM, MEF, NPE or VV for the other collections.

### Check a reproduction

```bash
python verify.py runs/real100.csv --set real --seed 100
python verify.py runs/synthetic100.csv --set synthetic --seed 100
```

For the default detail model in automatic mode, the checker matches filenames and selected branches and reports the largest absolute per-image difference for each available metric. It exits with a nonzero status if the image set, routing decisions or dataset means rounded to three decimals differ. This checks the reported precision, not bitwise identity. For unpaired data use the collection name, e.g. `python verify.py runs/LIME.csv --set LIME`.

## Reference scores

| LOL-v2 | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | NIQE ↓ | BRISQUE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Real | 22.814 | 0.845 | 0.165 | 0.155 | 3.867 | 12.933 |
| Synthetic | 25.689 | 0.931 | 0.059 | 0.068 | 4.064 | 13.321 |
| Mean | 24.251 | 0.888 | 0.112 | 0.111 | 3.965 | 13.127 |

`scores.csv` contains 600 paired records (200 inputs × 3 seeds) and 128 unpaired records. Average the scores across seeds for each paired input, then across images. No predictions are blended. For the unpaired results each dataset receives equal weight (NIQE 3.667, BRISQUE 13.490). All 128 unpaired inputs selected the synthetic checkpoint. The official test sets were evaluated repeatedly during the study.

## Attribution

The backbone in `retinexformer.py` is adapted from [Retinexformer, commit 1e9a0ef](https://github.com/caiyuanhao1998/Retinexformer/blob/1e9a0efce4b306b6701b824768370ff26066c32a/basicsr/models/archs/RetinexFormer_arch.py). Please cite Yuanhao Cai et al., *Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement*, ICCV 2023, when using the backbone.

The code is distributed under the [MIT license](LICENSE). The original copyright notice is retained. Datasets, upstream checkpoints and third-party metric assets remain subject to their respective terms.
