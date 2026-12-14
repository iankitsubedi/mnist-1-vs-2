# MNIST 1 vs 2: neural network from scratch

A 2-layer neural network built with only NumPy (no PyTorch or TensorFlow) that classifies handwritten digits 1 vs 2 from MNIST.

## Architecture

784 inputs -> 16 hidden neurons (ReLU) -> 1 output neuron (sigmoid)

- Loss: binary cross-entropy
- Training: gradient descent, learning rate 0.1, 1000 iterations
- Forward pass, backward pass and parameter updates written by hand and vectorized

## Results

| Set | Accuracy |
|---|---|
| Train | 99.26% |
| Test | 99.16% |

## Run it

Install the requirements with `pip install -r requirements.txt`, then start the drawing app with `streamlit run app.py`. The training code is in `notebooks/main.ipynb`.

## Limitations

The model only knows the digits 1 and 2, so any other digit will still be classified as one of them. A plain fully connected network is also sensitive to the position and thickness of the digit.