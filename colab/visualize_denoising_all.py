"""
Visualize the denoising process for all images in the dataset.
Creates one row per image showing the progression from noise to mask.
"""

import argparse
import os
from PIL import Image
import sys
import random
import numpy as np
import torch as th
import torch.distributed as dist
sys.path.append("..")
sys.path.append(".")
from content.drive.MyDrive.ATIA.guided_diffusion import dist_util, logger #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.resample import create_named_schedule_sampler #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.LungLoader import MyImageDataset #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.script_util import ( #type: ignore
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)

def visualize(img):
    """Normalize image to [0, 1] range."""
    _min = img.min()
    _max = img.max()
    if _max - _min > 0:
        normalized_img = (img - _min) / (_max - _min)
    else:
        normalized_img = img - _min
    return normalized_img


def set_seed(seed):
    """Set random seed for reproducibility."""
    th.manual_seed(seed)
    th.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def process_single_image(model, diffusion, conditional_img, mask, args, device, sample_idx):
    """Process a single image and return visualization data."""

    # Create 2-channel input: conditional_image + random_mask
    random_mask = th.randn_like(conditional_img)
    input_tensor = th.cat([conditional_img, random_mask], dim=1)

    shape = (args.batch_size, 2, args.image_size, args.image_size)

    # Prepare initial noisy input
    img = input_tensor.to(device)
    noise = th.randn_like(img[:, :1, ...]).to(device)
    x_noisy = th.cat((img[:, :-1, ...], noise), dim=1)

    # Store visualization steps
    saved_images = []

    # Add input image
    cond_img = visualize(conditional_img[0, 0, ...])
    saved_images.append(('input', cond_img.cpu().numpy()))

    # Get total number of timesteps
    total_steps = diffusion.num_timesteps

    # Collect samples at specific steps
    step_count = 0
    model_kwargs = {}

    for sample in diffusion.p_sample_loop_progressive(
        model,
        shape,
        noise=x_noisy,
        clip_denoised=args.clip_denoised,
        denoised_fn=None,
        cond_fn=None,
        org=None,
        model_kwargs=model_kwargs,
        device=device,
        progress=False,
    ):
        step_count += 1

        # Determine if we should save this step
        save_this_step = False

        if args.num_steps_to_save > 0 and total_steps > 0:
            # Calculate which steps to save to get evenly spaced samples
            if step_count == 1:
                # Calculate step intervals
                step_interval = total_steps / args.num_steps_to_save
                # Calculate which steps we'll save
                save_at_steps = [int(i * step_interval) for i in range(1, args.num_steps_to_save + 1)]
                # Ensure last step is included
                if total_steps not in save_at_steps:
                    save_at_steps[-1] = total_steps

            if step_count in save_at_steps:
                save_this_step = True

        if save_this_step:
            # Extract the denoised image
            if 'sample' in sample:
                current_sample = sample['sample']
            else:
                current_sample = sample

            # Get the mask channel (second channel)
            current_mask = current_sample[0, 0, ...].cpu()
            current_mask_vis = visualize(current_mask)

            saved_images.append((f'step_{step_count}', current_mask_vis.numpy()))

    # Add ground truth
    gt_mask = visualize(mask[0, 0, ...])
    saved_images.append(('ground_truth', gt_mask.cpu().numpy()))

    return saved_images


def create_all_images_grid(all_rows_data, output_dir):
    """Create a grid visualization with one row per image."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_images = len(all_rows_data)
    num_cols = len(all_rows_data[0])  # Assume all rows have same number of columns

    # Dataset names for each row
    dataset_names = ["Montgomery", "Shenzhen", "Darwin"]

    # Create figure with one row per image
    fig, axes = plt.subplots(num_images, num_cols, figsize=(2 * num_cols, 2 * num_images))

    # Handle case with single image
    if num_images == 1:
        axes = [axes]

    # Plot each row
    for row_idx, row_data in enumerate(all_rows_data):
        for col_idx, (label, img_data) in enumerate(row_data):
            if num_images == 1:
                ax = axes[col_idx]
            else:
                ax = axes[row_idx, col_idx]

            ax.imshow((img_data * 255).astype(np.uint8), cmap='gray')

            # Only show column titles on first row
            if row_idx == 0:
                ax.set_title(label, fontsize=8)

            ax.axis('off')

        # Add dataset name as ylabel for first column
        if num_images == 1:
            first_ax = axes[0]
        else:
            first_ax = axes[row_idx, 0]

        # Add dataset name if available
        if row_idx < len(dataset_names):
            first_ax.set_ylabel(dataset_names[row_idx], fontsize=10, fontweight='bold', rotation=0, labelpad=30, va='center')

    plt.tight_layout()

    grid_path = os.path.join(output_dir, "denoising_grid_all.png")
    plt.savefig(grid_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.log(f"Created full dataset grid: {grid_path}")


def main():
    args = create_argparser().parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    dist_util.setup_dist()
    logger.configure()

    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    # Load dataset
    ds = MyImageDataset(args.data_dir, data_split="test", is_text_file=True)
    datal = th.utils.data.DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    # Load model
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log(f"Model in_channels: {model.in_channels}")
    logger.log(f"Model out_channels: {model.out_channels}")
    logger.log(f"Total images in dataset: {len(ds)}")
    logger.log(f"Processing all images with {args.num_steps_to_save} denoising steps per image...")

    device = dist_util.dev()
    all_rows_data = []

    # Process each image in the dataset
    for sample_idx, (b, mask) in enumerate(datal):
        logger.log(f"Processing image {sample_idx + 1}/{len(ds)}...")

        # Convert to grayscale if needed
        if b.shape[1] > 1:
            b_gray = b[:, :1, ...]
        else:
            b_gray = b

        conditional_img = b_gray.to(device)

        # Process this image
        row_data = process_single_image(
            model, diffusion, conditional_img, mask, args, device, sample_idx
        )
        all_rows_data.append(row_data)

        # Optional: limit number of images processed
        if args.max_images > 0 and sample_idx + 1 >= args.max_images:
            logger.log(f"Reached max_images limit ({args.max_images})")
            break

    logger.log(f"\n✓ Processed {len(all_rows_data)} images")

    # Create the grid visualization
    logger.log("Creating grid visualization...")
    create_all_images_grid(all_rows_data, output_dir)

    logger.log(f"✓ Complete! Output saved to: {output_dir}")


def create_argparser():
    defaults = dict(
        data_dir="/content/combined/combined",
        clip_denoised=True,
        batch_size=1,
        use_ddim=False,
        model_path="/content/savedmodel007000.pt",
        timestep_respacing="50",  # Use only 50 steps instead of 1000
        seed=42,
        output_dir="./denoising_all_images",
        num_steps_to_save=8,  # Number of intermediate denoising steps to save per image
        max_images=0,  # Maximum number of images to process (0 = all)
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
