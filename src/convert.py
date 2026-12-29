"""Export the trained model to float32 and INT8 TensorFlow Lite."""
import argparse
import random
from pathlib import Path

import tensorflow as tf

from data import load_image, split_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    model = tf.keras.models.load_model("models/model.keras")
    model.export("models/saved_model")

    conv = tf.lite.TFLiteConverter.from_saved_model("models/saved_model")
    Path("models/model_float32.tflite").write_bytes(conv.convert())

    _, splits = split_files(args.data)
    samples = random.Random(42).sample(splits["train"],
                                       min(200, len(splits["train"])))

    def representative():
        for path, _ in samples:
            yield [load_image(path)[None, ...]]

    conv = tf.lite.TFLiteConverter.from_saved_model("models/saved_model")
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    Path("models/model_int8.tflite").write_bytes(conv.convert())
    print("Saved TFLite models to models/")


if __name__ == "__main__":
    main()
