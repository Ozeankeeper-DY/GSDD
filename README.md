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

### 1. Download fMoW-RGB

For fMoW, obtain the RGB JPEG images and their matching JSON metadata from the
[official dataset](https://github.com/fMoW/dataset). With the
[AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
installed, run these commands from the project directory:

```bash
mkdir -p data/fmow-rgb
aws s3 sync s3://spacenet-dataset/Hosted-Datasets/fmow/fmow-rgb/train/ data/fmow-rgb/train/ --no-sign-request
aws s3 sync s3://spacenet-dataset/Hosted-Datasets/fmow/fmow-rgb/val/ data/fmow-rgb/val/ --no-sign-request
```

Rerun the same commands after an interrupted download. Keep each image's JSON metadata
beside it and preserve the `split/category/scene/filename` directory structure. Allow
additional disk space for cropped images and extracted features.

### 2. Prepare crops, GSD, labels, and splits

Use the public [NeighborMAE split lists](https://github.com/LeungTsang/NeighborMAE/tree/da17917de09db72328e07582387d2360c9cb005c/split)
at the pinned revision below. These select 363,572 training images and 53,041 validation
images across 62 classes. Each line supplies an image path and its integer class label.
Preserve these lists and label IDs: do not merge the splits or randomly split individual
images again. The official validation split remains a validation set, including when
used to select the best checkpoint; it is not an independent test set.

```bash
mkdir -p data/splits
split_revision=da17917de09db72328e07582387d2360c9cb005c
for split in train val; do
  curl --fail --location --retry 3 \
    "https://raw.githubusercontent.com/LeungTsang/NeighborMAE/${split_revision}/split/fmow_baseline_${split}.txt" \
    --output "data/splits/fmow_baseline_${split}.txt"
done
```

For every listed image:

- Read the matching JSON file. Select the single bounding box whose `category` matches
  the image's category directory; use the label ID from the split list.
- Apply the adaptive context crop from the
  [fMoW baseline](https://github.com/fMoW/baseline/blob/26a59edde8f3a30af50df95c1ceb37f80f70d5ec/dataFunctions.py),
  using the decoded image dimensions and annotation pixel coordinates. Keep the native
  crop dimensions: omit the baseline's subsequent resize to 224 x 224 and do not pad.
- Read the positive `gsd` value from the image metadata, in meters per pixel. Cropping
  leaves GSD unchanged. The extractor later resamples the crop to its three target scales.
- Save the crop and one record in `data/crops.jsonl`. Stop on missing metadata, invalid
  GSD, or ambiguous boxes instead of silently dropping images.

<details>
<summary>Runnable preparation example (uses Pillow from requirements.txt)</summary>

Run from the project directory after downloading the images, metadata, and split lists.
This example retains the baseline's context and boundary rules, including its
width/image-height and height/image-width ratios. Pillow does not apply EXIF rotation
here. Crops are JPEGs saved at quality 95 without spatial resizing; JPEG re-encoding
does change pixel values slightly. It writes the index only after all crops succeed.
Rerunning regenerates the crops and index in these example output locations.

```bash
python - <<'PY'
import hashlib
import json
import math
from pathlib import Path
from PIL import Image

# The official dataset includes large satellite images.
Image.MAX_IMAGE_PIXELS = None

raw_root = Path("data/fmow-rgb")
crop_root = Path("data/crops")
index_path = Path("data/crops.jsonl")
split_specs = {
    "train": (363572, "883abb4454fddab6c5ae1ca83f410e1d8dfe9d8afbc58932f9d2752efe6704cd"),
    "val": (53041, "0c5375788323b4f4e39d924772556e28c01c48e394423af6fc06666307386cbb"),
}

def context(ratio):
    for threshold, value in ((0.1, 2), (0.2, 1), (0.3, 0.5), (0.4, 0.3), (0.5, 0.2)):
        if ratio < threshold:
            return value
    return 0.15

def prepare_sample(relative, label, split):
    source = raw_root / relative
    metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    gsd = float(metadata["gsd"])
    if not math.isfinite(gsd) or gsd <= 0:
        raise ValueError(f"Invalid GSD: {relative}")
    boxes = metadata["bounding_boxes"]
    boxes = [boxes] if isinstance(boxes, dict) else boxes
    matches = [box for box in boxes if box["category"] == relative.parts[1]]
    if len(matches) != 1:
        raise ValueError(f"Expected one category box: {relative}")
    x, y, w, h = matches[0]["box"]
    if w <= 2 or h <= 2:
        raise ValueError(f"Invalid box: {relative}")
    destination = crop_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial.jpg")
    with Image.open(source) as image:
        width, height = image.size
        wb = int(w * context(w / height) / 2)
        hb = int(h * context(h / width) / 2)
        left, top = max(0, x - wb), max(0, y - hb)
        right, bottom = min(width, x + w + wb), min(height, y + h + hb)
        if left >= right or top >= bottom:
            raise ValueError(f"Empty crop: {relative}")
        image.crop((left, top, right, bottom)).convert("RGB").save(
            temporary, format="JPEG", quality=95, subsampling=2)
    temporary.replace(destination)
    return {"id": relative.as_posix(),
            "image": destination.relative_to(index_path.parent).as_posix(),
            "gsd": gsd, "label": label, "split": split}

# Validate the complete lists before processing any images.
records, seen, class_ids = [], set(), {}
for split, (count, digest) in split_specs.items():
    content = Path(f"data/splits/fmow_baseline_{split}.txt").read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Split list checksum mismatch: {split}")
    lines = content.decode("utf-8").splitlines()
    if len(lines) != count:
        raise ValueError(f"Unexpected split size: {split}")
    for line in lines:
        name, label = line.rsplit(maxsplit=1)
        relative = Path(name).relative_to("fmow_baseline")
        label = int(label)
        if relative.parts[0] != split or ".." in relative.parts or not 0 <= label < 62:
            raise ValueError(f"Invalid split entry: {name}")
        if relative in seen:
            raise ValueError(f"Duplicate image: {name}")
        seen.add(relative)
        category = relative.parts[1]
        if class_ids.setdefault(category, label) != label:
            raise ValueError(f"Inconsistent class ID: {category}")
        records.append((relative, label, split))
if len(class_ids) != 62 or set(class_ids.values()) != set(range(62)):
    raise ValueError("Expected one consistent mapping for all 62 classes")

index_path.parent.mkdir(parents=True, exist_ok=True)
temporary_index = index_path.with_suffix(".jsonl.tmp")
with temporary_index.open("w", encoding="utf-8") as handle:
    for number, args in enumerate(records, 1):
        handle.write(json.dumps(prepare_sample(*args)) + "\n")
        if number % 1000 == 0:
            print(f"Prepared {number}/{len(records)} crops", flush=True)
temporary_index.replace(index_path)
print(f"Wrote {len(records)} records to {index_path}")
PY
```

</details>

For another dataset or a custom preprocessing tool, create the same JSONL format.
The following records are fictional examples:

```json
{"id":"synthetic_train_example","image":"crops/synthetic_train.jpg","gsd":0.8,"label":0,"split":"train"}
{"id":"synthetic_val_example","image":"crops/synthetic_val.jpg","gsd":1.2,"label":0,"split":"val"}
```

Image paths are relative to the index directory. Both splits must be nonempty, with
unique IDs and image paths across the index and one consistent class ordering (IDs 0-61).
If your own preprocessing resizes images, update GSD to match the new pixel size.
Downloaded lists and generated indexes remain local; they are not included in this package.

### 3. Prepare the encoder and configuration

Obtain the [official DINOv3 source](https://github.com/facebookresearch/dinov3):

```bash
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
cp config.example.json config.json
```

Use **DINOv3 ViT-L/16 pretrained on LVD-1689M** from
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
Request access and accept the model's terms on that page using your Hugging Face account.
After access is granted, download the exact `model.safetensors` revision used by the template:

```bash
python -m pip install --upgrade huggingface_hub
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m model.safetensors \
  --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 \
  --local-dir weights
```

These commands use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
Set `encoder.repository`, `encoder.weights`, and the `data` paths in `config.json`.
Paths are relative to the configuration file; the example locations above match the template.
Extraction checks the source commit and the weight SHA256 specified in the template before
loading the encoder. Keep these identity checks unchanged for this recipe; official `.pth`
weights or a different DINOv3 checkpoint cannot be substituted directly.

### 4. Extract features and train

```bash
python extract.py --config config.json
python train.py --config config.json
```

Features are stored as one NPZ file per scene. Existing SQLite caches require conversion.
After an extraction interruption, rerun the extraction command to reuse completed scenes.

### 5. Resume or evaluate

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
