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
    data = iter(datal)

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

    # Get the specified sample
    for i in range(args.sample_idx + 1):
        b, mask = next(data)

    # Convert to grayscale if needed
    if b.shape[1] > 1:
        b_gray = b[:, :1, ...]
    else:
        b_gray = b

    conditional_img = b_gray.to(dist_util.dev())

    # Save input image
    cond_img = visualize(conditional_img[0, 0, ...])
    input_path = os.path.join(output_dir, "input.png")
    Image.fromarray((cond_img.cpu().numpy() * 255).astype(np.uint8)).save(input_path)
    logger.log(f"Saved input image: {input_path}")

    # Save ground truth mask
    gt_mask = visualize(mask[0, 0, ...])
    gt_path = os.path.join(output_dir, "ground_truth.png")
    Image.fromarray((gt_mask.cpu().numpy() * 255).astype(np.uint8)).save(gt_path)
    logger.log(f"Saved ground truth: {gt_path}")

    logger.log("Starting denoising process visualization...")

    model_kwargs = {}

    # Create 2-channel input: conditional_image + random_mask
    random_mask = th.randn_like(conditional_img)
    input_tensor = th.cat([conditional_img, random_mask], dim=1)

    # Use the progressive sampling function
    device = dist_util.dev()
    shape = (args.batch_size, 2, args.image_size, args.image_size)

    # Prepare initial noisy input
    img = input_tensor.to(device)
    noise = th.randn_like(img[:, :1, ...]).to(device)
    x_noisy = th.cat((img[:, :-1, ...], noise), dim=1)

    # Save initial noise
    initial_noise = visualize(noise[0, 0, ...])
    noise_path = os.path.join(output_dir, "step_0000_initial_noise.png")
    Image.fromarray((initial_noise.cpu().numpy() * 255).astype(np.uint8)).save(noise_path)
    logger.log(f"Saved initial noise: {noise_path}")

    # Get total number of timesteps (respacing is already applied in diffusion object)
    total_steps = diffusion.num_timesteps
    logger.log(f"Total sampling steps (after respacing): {total_steps}")
    logger.log(f"Timestep respacing config: {args.timestep_respacing}")

    # Sample progressively and save intermediate steps
    step_count = 0
    saved_steps = []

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
        progress=False,  # Set to False to avoid the broken tqdm branch
    ):
        step_count += 1
        # Determine if we should save this step
        save_this_step = False

        if args.save_frequency > 0:
            # Save every N steps
            if step_count % args.save_frequency == 0:
                save_this_step = True
        else:
            # Save specific important steps based on actual progress
            if total_steps > 0:
                progress_percent = step_count / total_steps
                # Check if we're close to key percentages (with some tolerance)
                key_percentages = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
                for key_pct in key_percentages:
                    if abs(progress_percent - key_pct) < (1.0 / total_steps * 1.5):
                        save_this_step = True
                        break

        if save_this_step or args.save_all:
            # Extract the denoised image
            if 'sample' in sample:
                current_sample = sample['sample']
            else:
                current_sample = sample

            # Get the mask channel (second channel)
            current_mask = current_sample[0, 0, ...].cpu()
            current_mask_vis = visualize(current_mask)

            # Save the image
            step_filename = f"step_{step_count:04d}.png"
            step_path = os.path.join(output_dir, step_filename)
            Image.fromarray((current_mask_vis.numpy() * 255).astype(np.uint8)).save(step_path)

            saved_steps.append(step_count)
            logger.log(f"  Saved step {step_count}/{total_steps}: {step_filename}")

    logger.log(f"\n✓ Denoising visualization complete!")
    logger.log(f"  Total steps executed: {step_count}")
    logger.log(f"  Steps saved: {len(saved_steps)}")
    logger.log(f"  Output directory: {output_dir}")

    # Create a summary grid if requested
    if args.create_grid and len(saved_steps) > 0:
        create_summary_grid(output_dir, saved_steps, diffusion)


def create_summary_grid(output_dir, saved_steps, diffusion):
    """Create a grid visualization of the denoising process."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Load input and final output
    input_img = np.array(Image.open(os.path.join(output_dir, "input.png")))
    gt_img = np.array(Image.open(os.path.join(output_dir, "ground_truth.png")))

    # Load saved intermediate steps (max 12 for visualization)
    max_intermediate_steps = 10  # Number of intermediate denoising steps to show

    # Calculate how many intermediate steps to show (leave room for input and GT)
    num_intermediate = min(max_intermediate_steps, len(saved_steps))
    step_indices = np.linspace(0, len(saved_steps) - 1, num_intermediate, dtype=int)

    # Create figure: input + intermediate steps + GT
    n_cols = num_intermediate + 2
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3))

    if n_cols == 1:
        axes = [axes]

    # Plot input
    axes[0].imshow(input_img, cmap='gray')
    axes[0].set_title('Input', fontsize=10, fontweight='bold')
    axes[0].axis('off')

    # Plot intermediate steps
    for i, step_idx in enumerate(step_indices):
        step_num = saved_steps[step_idx]
        step_filename = f"step_{step_num:04d}.png"

        try:
            step_img = np.array(Image.open(os.path.join(output_dir, step_filename)))
            axes[i + 1].imshow(step_img, cmap='gray')
            axes[i + 1].set_title(f'Step {step_num}', fontsize=10)
            axes[i + 1].axis('off')
        except Exception as e:
            logger.log(f"Warning: Could not load {step_filename}: {e}")
            axes[i + 1].axis('off')

    # Plot ground truth (always in the last position)
    axes[num_intermediate + 1].imshow(gt_img, cmap='gray')
    axes[num_intermediate + 1].set_title('Ground Truth', fontsize=10, fontweight='bold')
    axes[num_intermediate + 1].axis('off')

    plt.suptitle('Denoising Process Progression', fontsize=14, fontweight='bold')
    plt.tight_layout()

    grid_path = os.path.join(output_dir, "denoising_grid.png")
    plt.savefig(grid_path, dpi=200, bbox_inches='tight')
    plt.close()

    logger.log(f"  Created summary grid: {grid_path}")


def create_argparser():
    defaults = dict(
        data_dir="/content/combined/combined",
        clip_denoised=True,
        batch_size=1,
        use_ddim=False,
        model_path="/content/savedmodel008000.pt",
        timestep_respacing="50",  # Use only 50 steps instead of 1000
        seed=42,
        sample_idx=0,  # Which sample from the dataset to visualize
        output_dir="./denoising_steps",
        save_all=False,  # Save all steps or just key steps
        save_frequency=100,  # Save every N steps (0 = auto select key steps)
        create_grid=True,  # Create a summary grid visualization
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
