# MNIST 1 vs 2: neural network from scratch

A 2-layer neural network built with only NumPy (no PyTorch or TensorFlow) that classifies handwritten digits 1 vs 2 from MNIST, with a Streamlit app where you can draw a digit and get a prediction.

**Live demo: https://mnist-1-vs-2.streamlit.app/**

The app may need a moment to wake up if nobody has used it recently.

## Architecture

784 inputs -> 16 hidden neurons (ReLU) -> 1 output neuron (sigmoid)

- Loss: binary cross-entropy
- Training: gradient descent, learning rate 0.1, 1000 iterations
- Initialization: small random weights (scaled by 0.01), zero biases
- Forward pass, backward pass and parameter updates are written by hand and vectorized

## Data

MNIST, filtered to the digits 1 and 2 (14,867 images). Pixels are scaled to 0-1, and the data is split 80/20 into train (11,893) and test (2,974) sets, keeping the same 1/2 ratio in both.

## Results

| Set | Accuracy |
|---|---|
| Train | 99.26% |
| Test | 99.16% |

The train and test accuracies are close, so the model is not overfitting.

## How the app works

The drawing is cropped to the digit, scaled to fit a 20x20 box, and centered in a 28x28 image, the same way MNIST digits are laid out. The 784 pixel values then go through the saved network (`model.npz`) to produce the probability that the digit is a 2.

## Project structure

- `app.py`: the Streamlit drawing app
- `model.npz`: trained weights (W1, b1, W2, b2)
- `notebooks/main.ipynb`: data preparation, the network, training and evaluation
- `requirements.txt`: dependencies for the app

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```

To rerun the notebook, also install `scikit-learn`, `matplotlib` and `jupyter`.

## Limitations

- The 99.16% test accuracy is measured on MNIST test images. On digits drawn in the live demo, the model is not that good: it is noticeably less reliable, and I have not measured its accuracy there.
- A plain fully connected network treats the 784 pixels as unrelated inputs, so it is sensitive to the position, size and thickness of the digit. The app crops, rescales and centers the drawing to help, but this does not fully fix the problem. Convolutional networks handle this much better.
- The model only knows the digits 1 and 2, so any other digit will still be classified as one of them, sometimes with high confidence.
