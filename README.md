# image-extract

Utilities for extracting dominant colors from images and mapping them to approximate PCCS tone labels.

This repository includes:
- RGB/Lab-based tone extraction pipelines
- Region-based and Gaussian/prototype-based PCCS tone scoring
- Optional SAM-based foreground segmentation
- Visualization helpers for tone regions and tone activation maps

## Requirements

- Python 3.10+
- See `requirements.txt`

Install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project Structure

- `box.py`: Dominant color extraction and nearest-tone matching in `(L*, C*)` with fixed tone centers.
- `box_conf.py`: Region-based tone confidence from segmented PNGs in `./result/segment`.
- `box_visualize.py`: Rectangle visualization of tone regions used by `box_conf.py`.
- `gaussian.py`: Prototype (Gaussian-like) tone scoring with optional low/high chroma gates.
- `gaussian_visualize.py`: Visualize tone prototypes, ellipses, and activation heatmaps.
- `nt_vivid.py`: NT-system style pipeline using Munsell conversion (requires `colour-science` support).  
  Based on: https://patents.google.com/patent/EP2866008B1/en
- `sam.py`: Segment Anything example using a box prompt and export to transparent PNG.

## Input / Output Conventions

Create an `images` folder in the project root and place all input images under it.

- Use input images from paths under `./images/...` (for example `./images/banner`, `./images/icon`).
- `gaussian.py` expects input images in `./images/banner`.
- `sam.py` reads `./images/banner/006.jpeg` by default and writes segmented PNG files to `./result/segment`.
- `box_conf.py` reads segmented images from `./result/segment`.
- `nt_vivid.py` currently runs on `./images/icon/4.png`.

If you use different filenames, keep them under `./images` and update script paths accordingly.

## Usage

Run each script directly:

```bash
python gaussian.py
python gaussian_visualize.py
python box_conf.py
python box_visualize.py
python nt_vivid.py
python box.py path/to/image.png
```

For SAM segmentation:

```bash
python sam.py
```

Before running `sam.py`, install Segment Anything and provide a checkpoint:

```bash
git clone https://github.com/facebookresearch/segment-anything.git
pip install -e ./segment-anything
# Download a checkpoint (for example sam_vit_h_4b8939.pth) into ./models
```

Then set `checkpoint_path`, `model_type`, input image path, and box coordinates in `sam.py` as needed.

## Notes

- Tone boundaries/prototypes are heuristic and should be calibrated for production use.
- `nt_vivid.py` falls back to unknown tone output if Munsell conversion is unavailable.
- Some comments and console messages are in Korean.
- This README was drafted with assistance from an LLM and reviewed/edited by the author.
