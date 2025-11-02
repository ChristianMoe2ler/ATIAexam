"""
Generate 10 samples for each test image and save to predictions folder.
Uses test mode to get filenames and saves predictions with proper naming.
"""

import argparse
import os
from PIL import Image
import sys
import random
sys.path.append("..")
sys.path.append(".")
import numpy as np
import time
import torch as th
import torch.distributed as dist
from content.drive.MyDrive.ATIA.guided_diffusion import dist_util, logger # type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.LungLoader import MyImageDataset # type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.script_util import ( # type: ignore
    NUM_CLASSES,
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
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


def main():
    args = create_argparser().parse_args()
    dist_util.setup_dist()
    logger.configure()

    # Create predictions directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger.log(f"Output directory: {args.output_dir}")

    logger.log("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    # Load dataset in test mode
    ds = MyImageDataset(
        args.data_dir,
        data_split=args.data_split,
        is_text_file=args.is_text_file,
        test=True  # Enable test mode to track filenames
    )
    datal = th.utils.data.DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    # Load model
    logger.log(f"Loading model from: {args.model_path}")
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log(f"Model in_channels: {model.in_channels}")
    logger.log(f"Model out_channels: {model.out_channels}")
    logger.log(f"Generating {args.num_samples} samples per input...")
    logger.log(f"Processing {args.num_images} images from test set...")

    # Process each input image
    for img_idx in range(min(args.num_images, len(ds))):
        b, mask = ds[img_idx]  # Get single image and mask
        b = b.unsqueeze(0)  # Add batch dimension
        mask = mask.unsqueeze(0)

        # Get filename for this image
        filename = ds.get_filename(img_idx)
        base_filename = os.path.splitext(filename)[0]

        logger.log(f"\n[{img_idx+1}/{min(args.num_images, len(ds))}] Processing: {filename}")

        # Convert to grayscale if needed
        if b.shape[1] > 1:
            b_gray = b[:, :1, ...]
        else:
            b_gray = b

        conditional_img = b_gray.to(dist_util.dev())

        # Save input image to predictions folder
        cond_img = visualize(conditional_img[0, 0, ...])
        input_img_path = os.path.join(args.output_dir, f"{base_filename}_input.png")
        Image.fromarray((cond_img.cpu().numpy() * 255).astype(np.uint8)).save(input_img_path)
        logger.log(f"  Saved input image: {input_img_path}")

        # Store all generated masks for this input
        all_masks = []

        # Generate multiple samples with different seeds
        for i in range(args.num_samples):
            # Set unique seed for each sample
            seed = args.base_seed + img_idx * 1000 + i
            set_seed(seed)

            logger.log(f"  Generating sample {i+1}/{args.num_samples} with seed {seed}...")

            model_kwargs = {}
            start_time = time.time()

            # Use p_sample_loop_known for conditional sampling
            sample_fn = (
                diffusion.p_sample_loop_known if not args.use_ddim
                else diffusion.ddim_sample_loop_known
            )

            # Create 2-channel input: conditional_image + random_mask
            random_mask = th.randn_like(conditional_img)
            input_tensor = th.cat([conditional_img, random_mask], dim=1)

            sample, x_noisy, org = sample_fn(
                model,
                (args.batch_size, 2, args.image_size, args.image_size),
                input_tensor,
                clip_denoised=args.clip_denoised,
                model_kwargs=model_kwargs,
            )

            end_time = time.time()
            logger.log(f"    Time: {(end_time - start_time):.2f}s")

            # Save individual sample
            output_mask = sample[0, 0, ...].cpu()  # Generated mask
            all_masks.append(output_mask.numpy())

        # Convert to numpy array for statistics
        all_masks = np.array(all_masks)  # Shape: (num_samples, H, W)

        # Compute statistics
        mean_mask = np.mean(all_masks, axis=0)  # Shape: (H, W)
        var_mask = np.var(all_masks, axis=0)    # Shape: (H, W)
        std_mask = np.std(all_masks, axis=0)    # Shape: (H, W)

        logger.log(f"  Statistics computed:")
        logger.log(f"    Mean range: [{mean_mask.min():.4f}, {mean_mask.max():.4f}]")
        logger.log(f"    Variance range: [{var_mask.min():.4f}, {var_mask.max():.4f}]")
        logger.log(f"    Std range: [{std_mask.min():.4f}, {std_mask.max():.4f}]")

        # Save mean mask
        mean_mask_vis = visualize(th.from_numpy(mean_mask))
        mean_path = os.path.join(args.output_dir, f"{base_filename}_mean.png")
        Image.fromarray((mean_mask_vis.numpy() * 255).astype(np.uint8)).save(mean_path)

        if args.save_tensors:
            th.save(th.from_numpy(mean_mask), os.path.join(args.output_dir, f"{base_filename}_mean.pt"))

        logger.log(f"  Saved mean: {mean_path}")

        # Save variance and std with colormaps if requested
        if args.save_statistics:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Variance colormap
            var_mask_vis = visualize(th.from_numpy(var_mask))
            var_path = os.path.join(args.output_dir, f"{base_filename}_variance.png")
            Image.fromarray((var_mask_vis.numpy() * 255).astype(np.uint8)).save(var_path)

            fig, ax = plt.subplots(figsize=(8, 8))
            im = ax.imshow(var_mask, cmap='hot', interpolation='nearest')
            ax.set_title(f'Variance Map - {base_filename}')
            plt.colorbar(im, ax=ax, label='Variance')
            ax.axis('off')
            var_colormap_path = os.path.join(args.output_dir, f"{base_filename}_variance_colormap.png")
            plt.savefig(var_colormap_path, bbox_inches='tight', dpi=150)
            plt.close()

            # Std colormap
            std_mask_vis = visualize(th.from_numpy(std_mask))
            std_path = os.path.join(args.output_dir, f"{base_filename}_std.png")
            Image.fromarray((std_mask_vis.numpy() * 255).astype(np.uint8)).save(std_path)

            fig, ax = plt.subplots(figsize=(8, 8))
            im = ax.imshow(std_mask, cmap='viridis', interpolation='nearest')
            ax.set_title(f'Standard Deviation Map - {base_filename}')
            plt.colorbar(im, ax=ax, label='Standard Deviation')
            ax.axis('off')
            std_colormap_path = os.path.join(args.output_dir, f"{base_filename}_std_colormap.png")
            plt.savefig(std_colormap_path, bbox_inches='tight', dpi=150)
            plt.close()

            if args.save_tensors:
                th.save(th.from_numpy(var_mask), os.path.join(args.output_dir, f"{base_filename}_variance.pt"))
                th.save(th.from_numpy(std_mask), os.path.join(args.output_dir, f"{base_filename}_std.pt"))

            logger.log(f"  Saved variance and std maps")

            # Create summary figure
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            axes[0].imshow(cond_img.cpu().numpy(), cmap='gray')
            axes[0].set_title('Input Image')
            axes[0].axis('off')

            axes[1].imshow(mean_mask_vis.numpy(), cmap='gray')
            axes[1].set_title('Mean Mask')
            axes[1].axis('off')

            im2 = axes[2].imshow(var_mask, cmap='hot')
            axes[2].set_title('Variance')
            axes[2].axis('off')
            plt.colorbar(im2, ax=axes[2], fraction=0.046)

            im3 = axes[3].imshow(std_mask, cmap='viridis')
            axes[3].set_title('Standard Deviation')
            axes[3].axis('off')
            plt.colorbar(im3, ax=axes[3], fraction=0.046)

            summary_path = os.path.join(args.output_dir, f"{base_filename}_summary.png")
            plt.savefig(summary_path, bbox_inches='tight', dpi=200)
            plt.close()
            logger.log(f"  Saved summary: {summary_path}")

    logger.log(f"\nProcessing complete!")
    logger.log(f"  Processed {min(args.num_images, len(ds))} images")
    logger.log(f"  Generated {args.num_samples} samples per image")
    logger.log(f"  All predictions saved to: {args.output_dir}")


def create_argparser():
    defaults = dict(
        data_dir="/content/combined/combined/",
        data_split="val",  # Can be "train", "val", or "test"
        is_text_file=True,  # Whether to use .txt file for data loading
        output_dir="predictions",  # Output directory for predictions
        clip_denoised=True,
        num_images=10,  # Number of images to process from test set
        num_samples=10,  # Number of samples to generate per image
        batch_size=1,
        use_ddim=False,
        model_path="/content/savedmodel008000.pt",
        timestep_respacing="50",  # Use only 50 steps instead of 1000
        base_seed=42,  # Base seed for reproducibility
        save_tensors=False,  # Whether to save .pt files
        save_statistics=True,  # Whether to save variance/std colormaps and summary figures
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
