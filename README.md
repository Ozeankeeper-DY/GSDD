# Geographic Scale-Guided Multiscale Graph Learning for Remote Sensing Scene Classification

Cropped RGB images -> frozen DINOv3 features -> three-scale GNN -> scene classification.

The architecture uses **2 message-passing (MP) blocks per scale**, **2/8 diffusion steps**
for the auxiliary branches, and **masked mean pooling**. All three scales share the same
frozen encoder weights. Each GNN branch has its own parameters.
This package provides a minimal implementation of feature extraction, training, validation,
and a synthetic example. It includes no experimental results.

## Architecture

| Component | Configuration |
| --- | --- |
| Encoder | DINOv3 ViT-L/16, LVD1689M, 24 blocks, fully frozen, evaluation mode |
| Input | Cropped RGB images; GSD in m/px; cropping alone preserves GSD |
| Resampling | 1 / 2 / 4 m/px, bicubic interpolation, round-half-up dimensions |
| Tiles | 224px core + 32px halo on each side = 288px input; retain the central 14 x 14 tokens |
| Features | 1024-dimensional `x_norm_patchtokens`; stitched into variable-sized grids; FP16 storage |
| Node spacing | 16 / 32 / 64 m |
| Branch | Linear 1024->128 + LayerNorm + 2 MP blocks |
| MP | Local eight-neighbor attention, no self-edges, one head, Q/K dimension 16; residual connections, LayerNorm, FFN |
| FFN | 128->256->128, GELU, dropout=0.2 |
| Cross-scale processing | Linear 128->128 -> bilinear alignment in physical coordinates -> norm cap -> fixed diffusion |
| Diffusion | 2 steps for the 32m branch; 8 steps for the 64m branch; both operate on the 16m fine grid |
| Fusion | `H = H1 + gamma2*F2 + gamma4*F4`; `gamma=.25*sigmoid(logit)`, initialized to 0.1 |
| Classification | Node-wise Linear->GELU->Dropout -> masked mean pooling -> Linear 128->62 |

A valid node is a token with positive overlap with the image, including partially covered
boundary tokens. Mean pooling assigns equal weight to all valid nodes. `valid_fraction`
determines validity; it is not used as an area weight for pooling. Padding nodes do not
participate in attention, diffusion, or pooling. Isolated nodes receive zero neighbor context.

Alignment uses physical grid centers with the image's top-left corner as the origin.
Invalid contributors are removed, and interpolation weights are renormalized. The norm cap
is applied per scene: the auxiliary message's Frobenius norm cannot exceed that of the
fine-scale representation, with gradients stopped through the reference norm.
The diffusion operator is `T = I - (16^2/12)L`. Eight-neighbor edge weights are inverse squared
physical distances, and L is not degree-normalized.

## Files

```text
model.py             Three-scale GNN with two MP blocks per branch
encoder.py           Frozen encoder, weight conversion, tile extraction
extract.py           Cropped images to three-scale features
data.py              Feature loading, dynamic batching, padding
train.py             Training, validation, epoch-boundary recovery
utils.py             Configuration, paths, hashes, random states
demo.py              Synthetic example and structural checks
config.example.json  Configuration template
requirements.txt     Dependency versions
.gitignore           Explicit list of files eligible for Git tracking
```

## Installation and synthetic example

Requires Python 3.10+. Feature extraction uses Linux/macOS file locking.
The CUDA configuration requires a GPU with BF16 support.
Install PyTorch 2.9.1 for your device, then install the dependencies:

```bash
python -m pip install -r requirements.txt
python demo.py
```

The synthetic example runs on CPU without DINOv3 source code, pretrained weights, or real images.
It generates random three-scale features, checks padding, the two-block architecture, gradients,
and diffusion, then runs two training epochs, checks resuming a completed run, and evaluates it.
Generated files are stored in `demo_output/`, which is excluded by `.gitignore`.
Metrics on random data have no experimental meaning.
For another run, specify a new empty directory, such as `python demo.py --output demo_output_2`.

## Processing your cropped images

### 1. Prepare DINOv3 locally

Obtain the [official DINOv3 source code](https://github.com/facebookresearch/dinov3) and pretrained
weights you are authorized to use. The template pins the source commit and the SHA256 of the
HF `model.safetensors` file; the implementation checks both.
The loader supports the specified ViT-L/16 HF weight keys. Official `.pth` files cannot be
substituted directly for this template's weights.
DINOv3 source code, weights, and automatic download scripts are not bundled.

Prepare the source directory locally:

```bash
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
```

Copy `config.example.json` to a local `config.json` and set `encoder.repository` and
`encoder.weights`. Configuration paths are resolved relative to the configuration file's
directory. Absolute paths are also supported in your own local configuration.
The bundled template contains only relative placeholder paths.

### 2. Create a local image index

Set `data.images` to a JSONL file that you create locally. Each line contains:

```json
{"id":"synthetic_train_example","image":"crops/synthetic_train.jpg","gsd":0.8,"label":0,"split":"train"}
{"id":"synthetic_val_example","image":"crops/synthetic_val.jpg","gsd":1.2,"label":0,"split":"val"}
```

These are fictional examples; corresponding images and sample lists are not included.
`image` is relative to the index directory, and paths must remain inside that directory.
Sample IDs and image paths must be unique across train and val. Class IDs range from 0 to 61,
and both splits must use the same class ordering.

The implementation accepts images that have already been cropped. Bounding-box selection,
context expansion, and dataset split construction are upstream steps.
Use the actual cropped image dimensions and a GSD consistent with the image's pixel resolution.
If an image has been resized, update its GSD accordingly.
GSD is not inferred from filenames, and validation data is not reassigned as test data.

### 3. Extract frozen features

```bash
python extract.py --config config.json
```

A single frozen encoder processes the three scales of each image sequentially during extraction.
During GNN training, all three scales are used together.
`tile_batch_size=8` controls only the number of tiles encoded in one forward pass.

Each scene is saved as one NPZ file containing `x16/x32/x64` and the corresponding
`valid16/valid32/valid64` arrays. The generated `index.jsonl` records scene IDs, labels, splits,
relative cache paths, and grid shapes. `cache.json` records extraction provenance.
An incompatible cache directory is rejected. After an interruption, rerun the same command to
skip completed scenes; source image content hashes are checked before reusing cached features.

This minimal package uses one NPZ file per scene. The original project's SQLite/shard storage
implementation is not included. Evaluate file counts and I/O overhead for large datasets.
Existing SQLite caches require conversion before they can be used with this loader.

## Training, recovery, and validation

```bash
python train.py --config config.json
python train.py --config config.json --resume
python train.py --config config.json --evaluate
```

Template defaults: seed=42, 40 epochs, AdamW, learning rate=0.0006, weight decay=0.01,
cosine decay to zero, label smoothing=0.1, gradient norm clipping at 1, and BF16.
The training loss uses normalized inverse-square-root class-frequency weights computed from
the training split. Validation loss is unweighted cross-entropy.
For a small subset that does not contain all 62 classes, set `class_weight` to `none`.
For CPU execution, set both `device="cpu"` and `amp="float32"`.
These editable defaults do not imply that this frozen two-block version reproduces a reported score.

Each optimizer batch contains at most 64 scenes and **80000 padded nodes summed across all three scales**.
This is the template's budget parameter; memory requirements depend on the device and scene shapes.
A scene that exceeds the budget on its own causes an explicit error. Adjust the budget as needed;
the implementation does not automatically resize images or discard nodes.
Within each optimizer batch, scenes are grouped into microbatches with a padding ratio at most 2.
Gradients are accumulated using the loss denominator of the complete optimizer batch.
Because this implementation applies the budget across all three scales, its batch composition
and ordering may differ from the original project's historical experiments.

Validation runs after every epoch. Checkpoints are selected by **validation overall accuracy (OA)**;
ties retain the earlier epoch. Macro-F1 over the fixed set of 62 classes is also recorded.
Report these as **validation results**, without claiming independent test performance.

The output directory contains `last.pt`, `best_val.pt`, `history.csv`, and `run.json`.
`last.pt` stores the model, optimizer, scheduler, random states, history, and best weights.
Recovery starts from the last completed epoch, so an interrupted epoch is rerun.
Configuration, index, cache metadata, and training-code hashes are checked when resuming.
`--evaluate` loads `best_val.pt` and recomputes validation OA and Macro-F1.
Only one training process may write to a run directory at a time.
Resume only from trusted local checkpoints that you generated.
Bitwise numerical equality across different hardware or kernels is not guaranteed.

## Package contents

The package contains only source code, a configuration template, this README, and the synthetic
example generator. It excludes real data, real sample indexes, model weights, feature caches,
runtime logs, experimental results, machine-specific paths, and the architecture image attachment.

`.gitignore` uses an explicit file allowlist. Extend it manually when adding new public source files.
Use this package directory for uploading, and keep generated runtime directories local.

No project license is included at this stage. External dependencies, including DINOv3 and its
weights, must be obtained separately and used under their respective terms.
