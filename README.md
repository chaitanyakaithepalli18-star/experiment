# DigitLab — Real-Time MLP & CNN Digit Classifier

An interactive HTML5 Canvas web application where users draw handwritten digits (`0–9`) with a mouse, touchpad, or touch screen and view real-time class probabilities predicted by in-browser **MLP** and **CNN** classifiers.

## Dataset

Models are trained on the **MNIST in CSV** dataset by **Dariel Dato-on (`oddrationale`)**:
- Kaggle: [`oddrationale/mnist-in-csv`](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
- `mnist_train.csv` (60,000 samples) & `mnist_test.csv` (10,000 samples)

## Features

- **Interactive Drawing Canvas**: Smooth stroke rendering with undo (`Ctrl+Z`), clear (`C` / `Esc`), and adjustable brush size.
- **MNIST-Style Preprocessing**: Automatic bounding-box crop, aspect-preserving scaling, and center-of-mass alignment into a `28×28` preview.
- **Real-Time In-Browser Inference**:
  - **CNN**: `Conv2D(1→8, 3×3) → ReLU → MaxPool2×2 → Conv2D(8→16, 3×3) → ReLU → MaxPool2×2 → Dense(400→64) → ReLU → Dense(64→10)`
  - **MLP**: `784 → 128 → 64 → 10` (ReLU)
  - **Compare Both**: Side-by-side probability bars for CNN and MLP.

## Running Locally

Open `index.html` directly in a browser, or serve the folder over HTTP:

```bash
python -m http.server 8000
```

Then visit `http://localhost:8000`.

## Retraining Models

```bash
pip install -r requirements.txt
python train_models.py
```

`train_models.py` automatically downloads `oddrationale/mnist-in-csv` into `./data/`, trains both the MLP and CNN models, and exports the weights to `weights.js`.
