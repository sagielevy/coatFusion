# CoatFusion: Controllable Material Coating in Images [SIGGRAPH Asia 2026]

[![Project Website](https://img.shields.io/badge/Project-Website-007ec6)](https://sagielevy21.wixsite.com/slimshadersagie/coatfusion)
[![arXiv 2512.02143](https://img.shields.io/badge/arXiv-2512.02143-b31b1b)](https://arxiv.org/abs/2512.02143v2)
[![DataCoat110K Dataset](https://img.shields.io/badge/DataCoat110K-Dataset-ffb000)](https://huggingface.co/datasets/coatfusion/coat-fusion-assets-anonymous)
[![CoatFusion Model Weights](https://img.shields.io/badge/CoatFusion-Model%20Weights-8250df)](https://huggingface.co/datasets/coatfusion/coat-fusion-assets-anonymous/tree/main/model_weights/checkpoint-35000)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-4c1?logo=pytorch)](https://pytorch.org/)

> **Sagie Levy, Elad Aharoni, Matan Levy, Ariel Shamir, and Dani Lischinski**
>
> Accepted to *ACM Transactions on Graphics* (SIGGRAPH Asia 2026).

<p align="center">
  <img src="https://arxiv.org/html/2512.02143v2/figures/Teaser.jpg" width="760" alt="CoatFusion examples showing varnish and glaze, texture wrapping on fabric and wicker, adjustable coating thickness, and metallic and dielectric finishes">
</p>

CoatFusion applies a controllable material layer to objects in photos while preserving their geometry, shading, and fine surface details. A mask selects the region to coat, and a 2D albedo image specifies the color or pattern. Roughness and thickness are continuous controls. Metalness and transmission are on/off controls.

We train a LoRA on top of FLUX Fill using DataCoat110K, a synthetic dataset of approximately 110,000 paired examples. Cycle-consistent training alternates between applying the coating and recovering the original image and albedo.

## Quick start

Use a CUDA GPU and a Hugging Face account with access to [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev). From a terminal:

```bash
git clone https://github.com/sagielevy/coatFusion.git
cd coatFusion
python -m venv .venv
source .venv/bin/activate
python -m pip install -r material_coating_training/requirements.txt

hf auth login
hf download coatfusion/coat-fusion-assets-anonymous \
  --repo-type dataset \
  --include 'model_weights/checkpoint-35000/*' \
  --local-dir .
```

From the repository root, replace `source.jpg`, `mask.png`, and `albedo.png` with your inputs. Use a white mask over the region to coat and black elsewhere.

```bash
python material_coating_training/inference_inpaint_flux_lora.py \
  --pretrained_model_name_or_path black-forest-labs/FLUX.1-Fill-dev \
  --lora_weights_path model_weights/checkpoint-35000 \
  --source_images source.jpg --coat_masks mask.png --albedos albedo.png \
  --base_colors 0.5,0.3,0.8 --thicknesses 0.5 --roughnesses 0.35 \
  --metallics 0 --transmission_weights 0 \
  --task_options AT --uv_options spherical \
  --guidance_scale 30 --num_inference_steps 50 \
  --output_dir inference_outputs
```

For interactive use, open the [inference notebook](material_coating_training/inference_flux_fill_interactive.ipynb) with the same environment and install `jupyterlab` and `matplotlib`. Point `lora_weights_path` at `model_weights/checkpoint-35000` and replace the notebook's sample paths with your own inputs.

## Dataset and training

- **DataCoat110K** includes the training split (`coating_dataset_Training/`), benchmark (`coating_dataset_Benchmark/`), and Blender generator assets. Download the files you need from the [dataset repository](https://huggingface.co/datasets/coatfusion/coat-fusion-assets-anonymous/tree/main).
- **Dataset generation.** Install [the generator requirements](coating_dataset_generator/requirements.txt) in a separate environment. Place the Blender files, `Models/`, and `HDRIs/` under `coating_dataset_generator/`. See the [generator instructions](coating_dataset_generator/README.md) and [SLURM launcher](generate_dataset.sh).
- **Training.** Use the [JSONL generator](material_coating_training/dataset_step_jsonl_generator.py) to prepare the dataset manifest. See the [training script](material_coating_training/train_dreambooth_inpaint_lora_flux.py) and [example multi-GPU configuration](material_coating_training/train_flux_inpaint_multigpu_h200.sh).

## Citation

```bibtex
@article{levy2026coatfusion,
  title   = {{CoatFusion}: Controllable Material Coating in Images},
  author  = {Levy, Sagie and Aharoni, Elad and Levy, Matan and Shamir, Ariel and Lischinski, Dani},
  journal = {ACM Transactions on Graphics},
  year    = {2026},
  doi     = {10.1145/3842546}
}
```
