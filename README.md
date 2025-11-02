

# ATIA - Medical Image Segmentation with Diffusion Models

This repository contains implementations for lung segmentation using both DDPM (Denoising Diffusion Probabilistic Models) and traditional UNet architectures.

# Requirements
The required packages are listed in the pyproject.toml - use you favourite package manager, I use uv. To install simply call 'uv sync'

## Training

### DDPM Training

Train a diffusion model for lung segmentation:

```bash
python3 train_ddpm.py
```

The script uses hardcoded parameters optimized for 128x128 lung images with the following key settings:
- **Data**: `new_data_128/combined`
- **Image size**: 128x128
- **Channels**: 64 (reduced for computational efficiency)
- **Attention**: Resolutions 16 and 8 (adapted for smaller images)
- **Training**: 1000 diffusion steps, linear noise schedule
- **Saves**: Model checkpoints every 250 steps to `results/`

### UNet Training

Train a traditional UNet model for comparison:

```bash
python3 train_unet.py [OPTIONS]
```

**Key Options:**
```bash
# Basic training
python3 train_unet.py --data_dir new_data_128/combined/combined --epochs 100

# Custom architecture
python3 train_unet.py --model_channels 128 --num_res_blocks 2 --attention_resolutions 8 16

# Training settings
python3 train_unet.py --batch_size 4 --lr 0.001 --use_fp16

# Advanced options
python3 train_unet.py --use_compile --use_checkpoint --dropout 0.1
```

**Full argument list:**
- `--data_dir`: Dataset path (default: `new_data_128/combined/combined`)
- `--image_size`: Input size (default: 128)
- `--model_channels`: Base channels (default: 64)
- `--num_res_blocks`: Residual blocks per level (default: 2)
- `--attention_resolutions`: Where to apply attention (default: [8, 16])
- `--channel_mult`: Channel multipliers (default: [1, 1, 2, 3, 4])
- `--epochs`: Training epochs (default: 200)
- `--batch_size`: Batch size (default: 2)
- `--lr`: Learning rate (default: 1e-4)
- `--use_fp16`: Mixed precision training
- `--use_compile`: PyTorch compilation for speedup

## Inference

### DDPM Inference

Generate segmentation masks using the trained diffusion model:

```bash
python3 scripts/ddmp_inference.py [OPTIONS]
```

**Basic usage:**
```bash
# Default inference (10 samples per image)
python3 scripts/ddpm_inference.py --model_path results/savedmodel008000.pt

# Custom settings
python3 scripts/ddpm_inference.py \
    --model_path results/savedmodel008000.pt \
    --data_dir new_data_128/combined/combined \
    --output_dir predictions_custom \
    --num_samples 10 \
```

**Key Options:**
- `--model_path`: Path to trained DDPM model (required)
- `--data_dir`: Test data directory (default: `new_data_128/combined/combined`)
- `--output_dir`: Output directory for predictions
- `--num_samples`: Samples per image (default: 10)
- `--base_seed`: Random seed for reproducibility (default: 42)
- `--save_statistics`: Save variance/std analysis (default: True)

### UNet Inference

Generate segmentation masks using the trained UNet model:

```bash
python3 scripts/unet_inference.py [OPTIONS]
```

**Basic usage:**
```bash
# Default inference
python3 scripts/unet_inference.py --model_path results/UNet_small_run5/best_model.pt

# Custom settings
python3 scripts/unet_inference.py \
    --model_path results/best_unet.pt \
    --data_dir new_data_128/combined/combined \
    --output_dir unet_predictions \
    --threshold 0.5
```

**Key Options:**
- `--model_path`: Path to trained UNet model (required)
- `--data_dir`: Test data directory
- `--output_dir`: Output directory (default: `unet_predictions`)
- `--threshold`: Binary threshold (default: 0.5)
- `--save_comparison`: Save input/output comparison figures

## Evaluation

### DDPM Evaluation
```bash
python3 scripts/evaluate_predictions.py \
    --pred-dir predictions_run2Darwin \
    --masks-dir new_data_128/combined/combined/mask \
    --output DarwinRun2.csv
```

### UNet Evaluation
```bash
python3 scripts/evaluate_predictions.py \
    --pred-dir unet_predictions \
    --masks-dir new_data_128/combined/combined/mask \
    --output UNetResults.csv
```

## Visualization

Visualize the diffusion processes:

```bash
# Forward process (clean → noise)
python3 visualize_forward_process.py --sample_idx 0 --output_dir ./forward_steps

# Reverse process (noise → clean)  
python3 scripts/visualize_denoising.py --model_path results/savedmodel008000.pt --output_dir ./denoising_steps
```

## Data Structure

Ensure your data follows this structure:
```
datafolder/
├── image/           # Input chest X-rays
├── mask/            # Ground truth lung masks  
├── train.txt        # Training file list
├── val.txt          # Validation file list
└── test.txt         # Test file list
``` 