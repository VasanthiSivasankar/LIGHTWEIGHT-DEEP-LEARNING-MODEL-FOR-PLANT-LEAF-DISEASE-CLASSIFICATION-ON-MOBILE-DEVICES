"""Run a TFLite model on one image."""
import argparse
import json

import numpy as np
import tensorflow as tf

from data import load_image


class TFLiteModel:
    def __init__(self, path):
        self.net = tf.lite.Interpreter(model_path=path)
        self.net.allocate_tensors()
        self.inp = self.net.get_input_details()[0]
        self.out = self.net.get_output_details()[0]

    def __call__(self, image):
        x = image.numpy()[None, ...]
        if self.inp["dtype"] == np.uint8:
            scale, zero = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zero), 0, 255)
        self.net.set_tensor(self.inp["index"], x.astype(self.inp["dtype"]))
        self.net.invoke()
        y = self.net.get_tensor(self.out["index"])[0]
        if self.out["dtype"] == np.uint8:
            scale, zero = self.out["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="models/model_int8.tflite")
    args = ap.parse_args()

    with open("models/classes.json") as f:
        classes = json.load(f)
    probs = TFLiteModel(args.model)(load_image(args.image))
    for i in np.argsort(probs)[::-1][:3]:
        print(f"{classes[i]}: {probs[i]:.2%}")


if __name__ == "__main__":
    main()
