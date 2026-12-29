# Lightweight Deep Learning Model for Plant Leaf Disease Classification on Mobile Devices

Classifies plant leaf diseases with MobileNetV3-Small (transfer learning) and exports a quantized TensorFlow Lite model for on-device inference.

## Features
- Two-stage training: classifier head first, then fine-tuning
- Data augmentation (flip, rotation, zoom, contrast)
- TFLite export: float32 and full-integer INT8
- Evaluation of accuracy, macro F1, model size and latency

## Project structure
```
├── src/
│   ├── data.py       # loading and train/val/test split
│   ├── train.py      # training and fine-tuning
│   ├── convert.py    # TFLite conversion
│   ├── evaluate.py   # metrics on the test set
│   └── predict.py    # single-image prediction
├── data/             # dataset (not committed)
├── models/           # saved models (not committed)
├── results/          # metrics (generated)
└── requirements.txt
```

## Dataset
Designed for [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (use the colour images). Arrange it as one folder per class:
```
data/plantvillage/
├── Tomato___Early_blight/
├── Tomato___healthy/
└── ...
```

## Usage
```bash
pip install -r requirements.txt
python src/train.py --data data/plantvillage
python src/convert.py --data data/plantvillage
python src/evaluate.py --data data/plantvillage
python src/predict.py --image leaf.jpg
```

## Results
Fill in after training, using `results/metrics.json`.

| Model | Accuracy | Macro F1 | Size (MB) | Latency (ms) |
|---|---|---|---|---|
| TFLite float32 | | | | |
| TFLite INT8 | | | | |

Latency from `evaluate.py` is measured on your computer, not on a phone.

## Limitations
PlantVillage images have plain, controlled backgrounds, so accuracy on real field photos is likely to be much lower. Test on field images before relying on predictions.

## Future work
- Android app using the TFLite model
- Field-image dataset (e.g. PlantDoc)
- Pruning and knowledge distillation
