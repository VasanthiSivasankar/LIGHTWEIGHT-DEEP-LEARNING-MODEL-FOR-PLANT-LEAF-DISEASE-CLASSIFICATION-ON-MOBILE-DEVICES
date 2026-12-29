"""Dataset loading with a fixed, reproducible 70/15/15 split per class."""
import random
from pathlib import Path

import tensorflow as tf

IMG_SIZE = 224
EXTS = {".jpg", ".jpeg", ".png"}


def split_files(root, seed=42):
    classes = sorted(p.name for p in Path(root).iterdir() if p.is_dir())
    if not classes:
        raise SystemExit(f"No class folders found in {root}")
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(classes):
        files = sorted(str(f) for f in (Path(root) / name).iterdir()
                       if f.suffix.lower() in EXTS)
        random.Random(seed).shuffle(files)
        a, b = int(0.70 * len(files)), int(0.85 * len(files))
        for key, part in zip(splits, (files[:a], files[a:b], files[b:])):
            splits[key] += [(f, label) for f in part]
    return classes, splits


def load_image(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3,
                             expand_animations=False)
    return tf.image.resize(img, (IMG_SIZE, IMG_SIZE))  # values stay 0-255


def make_dataset(items, batch=32, shuffle=False):
    paths, labels = zip(*items)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42)
    ds = ds.map(lambda p, y: (load_image(p), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)
