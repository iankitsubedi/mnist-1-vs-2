import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

p = dict(np.load("model.npz"))          # W1, b1, W2, b2 saved from the notebook

def predict_prob(x):                     # x: (784, 1)
    A1 = relu(p["W1"] @ x + p["b1"])
    return sigmoid(p["W2"] @ A1 + p["b2"]).item()   # probability that it is a "2"

def preprocess(gray):                    # gray: (H, W) uint8, white digit on black
    img = Image.fromarray(gray)
    box = img.getbbox()                  # box around the non-black pixels
    if box is None:
        return None                      # nothing drawn yet
    img = img.crop(box)
    w, h = img.size
    scale = 20 / max(w, h)               # MNIST digits fit in a 20x20 box
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    out = Image.new("L", (28, 28), 0)    # black 28x28 canvas
    out.paste(img, ((28 - img.size[0]) // 2, (28 - img.size[1]) // 2))
    return np.array(out, dtype=np.float32).reshape(784, 1) / 255

st.title("Digit classifier: 1 vs 2")
st.write("Draw a 1 or a 2. The model only knows these two digits.")

canvas = st_canvas(
    stroke_width=20, stroke_color="#FFFFFF", background_color="#000000",
    height=280, width=280, drawing_mode="freedraw", key="canvas",
    return_image_data=True,
)

if canvas.image_data is not None:
    gray = canvas.image_data[:, :, 0].astype(np.uint8)
    x = preprocess(gray)
    if x is not None:
        prob2 = predict_prob(x)
        digit = 2 if prob2 > 0.5 else 1
        conf = max(prob2, 1 - prob2) * 100
        st.subheader(f"Prediction: {digit}  ({conf:.1f}% sure)")
        st.caption("What the model actually sees (28x28):")
        st.image(x.reshape(28, 28), width=140, clamp=True)