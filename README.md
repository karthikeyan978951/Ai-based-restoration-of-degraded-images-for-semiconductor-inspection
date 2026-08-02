# Semiconductor Inspection Image Restoration

A complete Python pipeline for grayscale semiconductor inspection image restoration using an enhanced SwinIR model.

## What is included

1. ✅ AI model: `model.py` defines `SwinIRRestorer` with CBAM and multi-scale fusion.
2. ✅ Training pipeline: `train.py`, `trainer.py`, `dataset.py`, and `losses.py`.
3. ✅ Inference pipeline: `inference.py` with folder and single-image support.
4. ✅ Evaluation pipeline: `test.py` with PSNR/SSIM/MSE metrics and visual comparisons.
5. ✅ GitHub-ready repository: flat layout, `.gitignore`, `requirements.txt`, and documentation.
6. ⭐ Streamlit web UI: `app.py` for browser-based inference.

## Repository structure

```
.
├── app.py
├── cbam.py
├── config.yaml
├── dataset.py
├── export.py
├── generate_synthetic_data.py
├── inference.py
├── LICENSE
├── losses.py
├── metrics.py
├── model.py
├── model_summary.py
├── README.md
├── requirements.txt
├── test.py
├── train.py
├── trainer.py
├── utils.py
├── weights/
├── outputs/
└── dataset/
```

## Setup

1. Create a virtual environment and activate it:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Synthetic data generation

```bash
python generate_synthetic_data.py --output_dir dataset --train_count 100 --val_count 20 --test_count 10 --size 128
```

## Training

```bash
python train.py --config config.yaml
```

## Evaluation

```bash
python test.py --config config.yaml --weights weights/model_best.pth
```

## Inference

Single image:

```bash
python inference.py --input path/to/image.png --output outputs/inference --config config.yaml --weights weights/model_best.pth
```

Folder:

```bash
python inference.py --input dataset/test/input --output outputs/inference --config config.yaml --weights weights/model_best.pth
```

## Streamlit app

```bash
streamlit run app.py
```

Then open the displayed local URL in Chrome.

## Export

```bash
python export.py --config config.yaml --weights weights/model_best.pth --format both --output_dir weights/exported
```

## Notes

- The model trains with 64×64 low-resolution patches and produces 2× super-resolved outputs.
- `weights/model_best.pth` is the default checkpoint path used by inference and test scripts.
- `outputs/` and `weights/` are excluded from Git via `.gitignore`.
