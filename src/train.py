"""Train MobileNetV3-Small: head first, then fine-tune the top layers."""
import argparse
import json

import tensorflow as tf
from tensorflow.keras import layers

from data import IMG_SIZE, make_dataset, split_files


# Applied to training data only, so it never ends up in the exported model.
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
], name="augment")


def build_model(num_classes, weights="imagenet"):
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
        weights=weights, pooling="avg")  # rescales 0-255 internally
    base.trainable = False
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)  # keep BatchNorm frozen
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--fine-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights", default="imagenet", help="imagenet or none")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(42)
    classes, splits = split_files(args.data)
    train = make_dataset(splits["train"], args.batch, shuffle=True)
    train = train.map(lambda x, y: (augment(x, training=True), y))
    val = make_dataset(splits["val"], args.batch)
    weights = None if args.weights == "none" else args.weights
    model, base = build_model(len(classes), weights)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3),
    ]
    compile_model(model, 1e-3)
    model.fit(train, validation_data=val, epochs=args.epochs,
              callbacks=callbacks)

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, 1e-5)
    model.fit(train, validation_data=val, epochs=args.fine_epochs,
              callbacks=callbacks)

    model.save("models/model.keras")
    with open("models/classes.json", "w") as f:
        json.dump(classes, f, indent=2)


if __name__ == "__main__":
    main()
