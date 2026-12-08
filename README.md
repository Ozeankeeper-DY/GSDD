# Geographic Scale-Guided Multiscale Graph Learning for Remote Sensing Scene Classification

A minimal implementation of scene classification using a frozen DINOv3 encoder and a
three-scale graph neural network. The workflow takes cropped RGB images and their ground
sampling distance (GSD), extracts features, and trains the graph classifier.

## Installation

Use Python 3.10+ on Linux or macOS. Install PyTorch 2.9.1 for your device, then:

```bash
python -m pip install -r requirements.txt
```

To try the implementation with synthetic data on CPU:

```bash
python demo.py
```

The demo needs no real images or pretrained weights. It writes its outputs to `demo_output/`.
For another run, select a new directory with `--output demo_output_2`.

## Using your own data

### 1. Prepare the encoder and configuration

Obtain the [official DINOv3 source](https://github.com/facebookresearch/dinov3):

```bash
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
cp config.example.json config.json
```

Provide the compatible DINOv3 ViT-L/16 LVD1689M Hugging Face `model.safetensors` weights locally.
Set `encoder.repository`, `encoder.weights`, and the `data` paths in `config.json`.
Paths are relative to the configuration file. The source commit and weight SHA256 must match
those specified in the template; official `.pth` weights cannot be substituted directly.

### 2. Prepare cropped images

Create the JSONL file specified by `data.images`. Each line describes one image:

```json
{"id":"synthetic_train_example","image":"crops/synthetic_train.jpg","gsd":0.8,"label":0,"split":"train"}
{"id":"synthetic_val_example","image":"crops/synthetic_val.jpg","gsd":1.2,"label":0,"split":"val"}
```

Replace these fictional entries with your own records. Image paths are relative to the index
directory. Use already-cropped RGB images, GSD in meters per pixel, and class IDs from 0 to 61.
Keep the same class ordering across both splits, with unique IDs and image paths.
If an image has been resized, update its GSD accordingly.

### 3. Extract features and train

```bash
python extract.py --config config.json
python train.py --config config.json
```

Features are stored as one NPZ file per scene. Existing SQLite caches require conversion.
After an extraction interruption, rerun the extraction command to reuse completed scenes.

### 4. Resume or evaluate

```bash
# Resume from the last completed epoch.
python train.py --config config.json --resume

# Evaluate the best checkpoint on the validation split.
python train.py --config config.json --evaluate
```

Training outputs are written to `data.output_dir`, including `last.pt`, `best_val.pt`, and
`history.csv`. Model selection uses validation overall accuracy (OA); Macro-F1 is also recorded.
Report these as validation results.

## Example parameters

The complete runnable configuration is provided in `config.example.json`.
One example set of training parameters, already included in that template, is:

```json
{
  "seed": 42,
  "epochs": 40,
  "learning_rate": 0.0006,
  "weight_decay": 0.01,
  "max_scenes": 64,
  "max_padded_nodes": 80000
}
```

These fields belong to the `training` section. Adjust the batch budget to your available memory.
The default uses CUDA with BF16. For CPU execution, set `device` to `cpu` and `amp` to `float32`
in both the `encoder` and `training` sections. For a subset missing any of the 62 classes,
set `training.class_weight` to `none`.

Data, pretrained weights, and experimental results are not included. No project license is supplied.
