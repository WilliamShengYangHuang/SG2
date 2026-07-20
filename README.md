# SG2

StyleGAN2/3-based training and creative inference app built with Gradio.

## Features

- Image projection to Z, W, W+
- Latent interpolation preview and video export
- Dataset packing from images, ZIP, or local folder
- Background training launcher with loss curve monitor
- Snapshot loading for quick model iteration

## Project Files

- SG2.py: Main Gradio application
- requirements.txt: Python dependencies
- .gitignore: Ignore local caches, checkpoints, outputs, and cloned stylegan3 source

## Quick Start

1. Create and activate a Python environment.
2. Install dependencies:

   pip install -r requirements.txt

3. Run the app:

   python SG2.py

The script will clone stylegan3 automatically into a local folder if it does not exist.

## Notes for GitHub

- Do not commit training outputs, dataset zips, or model checkpoints.
- Do not commit __pycache__.
- Do not commit local stylegan3 checkout unless you intentionally maintain a forked copy.

## Suggested Workflow

- Use this repository as your main teaching/creation codebase.
- Run long training on a GPU server/Colab.
- Keep inference UI for classroom demos and creative exploration.
