"""
Simple inference script for regular UNet model (non-diffusion).
Processes test images and generates segmentation masks using trained UNet model.
"""

import argparse
import os
from PIL import Image
import sys
import random
sys.path.append(".")
import numpy as np
import time
import torch as th
import torch.nn as nn
import pandas as pd
from scipy.spatial.distance import directed_hausdorff
from guided_diffusion import dist_util, logger
from guided_diffusion.LungLoader import MyImageDataset
from guided_diffusion.segmentation_unet import SegmentationUNet


def visualize(img):
    """Normalize image to [0, 1] range."""
    _min = img.min()
    _max = img.max()
    if _max - _min > 0:
        normalized_img = (img - _min) / (_max - _min)
    else:
        normalized_img = img - _min
    return normalized_img


def dice_score(pred, target, threshold=0.5):
    """Compute DICE score."""
    pred_binary = (th.sigmoid(pred) >= threshold).float()
    target_binary = (target >= threshold).float()

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum()

    if union == 0:
        return 1.0

    return (2.0 * intersection / union).item()


def soft_dice_score(pred, target, smooth=1e-6):
    """
    Compute Soft DICE score (differentiable version).
    Uses sigmoid probabilities instead of binary thresholding.
    
    Args:
        pred: Predicted mask tensor (logits)
        target: Ground truth mask tensor (should be binary 0/1)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Soft DICE score (higher is better, range [0, 1])
    """
    # Apply sigmoid to get probabilities
    pred_probs = th.sigmoid(pred)
    
    # Ensure target is binary (0/1)
    target_binary = (target >= 0.5).float()
    
    # Flatten tensors
    pred_flat = pred_probs.view(-1)
    target_flat = target_binary.view(-1)
    
    # Compute soft intersection and union
    intersection = (pred_flat * target_flat).sum()
    pred_sum = pred_flat.sum()
    target_sum = target_flat.sum()
    
    # Soft DICE formula: 2 * intersection / (pred_sum + target_sum)
    soft_dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    
    return soft_dice.item()

def hausdorff_distance(pred, target, threshold=0.5):
    """
    Compute Hausdorff distance between prediction and target.

    Args:
        pred: Predicted mask tensor (logits, will be sigmoid'd and thresholded)
        target: Ground truth mask tensor
        threshold: Threshold to binarize predictions

    Returns:
        Hausdorff distance (lower is better, in pixels)
    """
    # Convert to binary numpy arrays
    pred_binary = (th.sigmoid(pred) >= threshold).float().cpu().numpy()
    target_binary = (target >= threshold).float().cpu().numpy()

    # Remove batch and channel dimensions
    if pred_binary.ndim > 2:
        pred_binary = pred_binary.squeeze()
    if target_binary.ndim > 2:
        target_binary = target_binary.squeeze()

    # Get coordinates of foreground pixels
    pred_points = np.argwhere(pred_binary > 0)
    target_points = np.argwhere(target_binary > 0)

    # Handle empty masks
    if len(pred_points) == 0 or len(target_points) == 0:
        if len(pred_points) == 0 and len(target_points) == 0:
            return 0.0
        else:
            # Return diagonal of image as worst case
            return np.sqrt(pred_binary.shape[0]**2 + pred_binary.shape[1]**2)

    # Compute Hausdorff distance (max of directed distances)
    hd_1 = directed_hausdorff(pred_points, target_points)[0]
    hd_2 = directed_hausdorff(target_points, pred_points)[0]
    hd = max(hd_1, hd_2)

    return hd


def average_hausdorff_distance(pred, target, threshold=0.5):
    """
    Compute Average Hausdorff distance between prediction and target.

    Args:
        pred: Predicted mask tensor (logits, will be sigmoid'd and thresholded)
        target: Ground truth mask tensor
        threshold: Threshold to binarize predictions

    Returns:
        Average Hausdorff distance (lower is better, in pixels)
    """
    # Convert to binary numpy arrays
    pred_binary = (th.sigmoid(pred) >= threshold).float().cpu().numpy()
    target_binary = (target >= threshold).float().cpu().numpy()

    # Remove batch and channel dimensions
    if pred_binary.ndim > 2:
        pred_binary = pred_binary.squeeze()
    if target_binary.ndim > 2:
        target_binary = target_binary.squeeze()

    # Get coordinates of foreground pixels
    pred_points = np.argwhere(pred_binary > 0)
    target_points = np.argwhere(target_binary > 0)

    # Handle empty masks
    if len(pred_points) == 0 or len(target_points) == 0:
        if len(pred_points) == 0 and len(target_points) == 0:
            return 0.0
        else:
            return np.sqrt(pred_binary.shape[0]**2 + pred_binary.shape[1]**2)

    # Compute Average Hausdorff distance (average of directed distances)
    hd_1 = directed_hausdorff(pred_points, target_points)[0]
    hd_2 = directed_hausdorff(target_points, pred_points)[0]
    ahd = (hd_1 + hd_2) / 2.0

    return ahd

def calculate_entropy(prediction, eps=1e-8):
    """
    Calculate entropy for a single grayscale prediction mask using the formula:
    H(Ŝ_k) = -1/|Ŝ_k| * Σ_{i∈Ŝ_k} [p_i · ln(p_i) + (1 - p_i) · ln(1 - p_i)]
    
    Args:
        prediction: Grayscale prediction mask (PyTorch tensor or NumPy array), values in [0, 1], shape (H, W)
        eps: Small epsilon to avoid log(0)
    
    Returns:
        Entropy value as float
    """
    # Convert PyTorch tensor to NumPy if needed
    if hasattr(prediction, 'cpu'):
        # It's a PyTorch tensor, convert to numpy
        prediction = th.sigmoid(prediction).cpu().numpy()
        if prediction.ndim > 2:
            prediction = prediction.squeeze()
    
    # Ensure prediction is a numpy array
    if not isinstance(prediction, np.ndarray):
        prediction = np.array(prediction)
    
    # Check for any NaN or infinite values in input
    if np.any(np.isnan(prediction)) or np.any(np.isinf(prediction)):
        print("Warning: NaN or inf values detected in prediction input")
        prediction = np.nan_to_num(prediction, nan=0.5, posinf=1.0, neginf=0.0)
    
    # Ensure values are in valid range [0, 1] with more conservative epsilon
    eps = max(eps, 1e-7)  # Use larger epsilon for better numerical stability
    prediction = np.clip(prediction, eps, 1 - eps)
    
    # Get pixels where prediction > 0.5 (set Ŝ_k)
    mask = prediction > 0.5
    masked_predictions = prediction[mask]
    
    if len(masked_predictions) == 0:
        return 0.0
    
    # Additional clipping for the masked predictions to ensure numerical stability
    p = np.clip(masked_predictions, eps, 1 - eps)
    
    # Calculate entropy with numerical stability checks
    # Use np.where to handle edge cases more safely
    log_p = np.where(p > eps, np.log(p), np.log(eps))
    log_1_minus_p = np.where((1 - p) > eps, np.log(1 - p), np.log(eps))
    
    entropy_terms = p * log_p + (1 - p) * log_1_minus_p
    
    # Check for NaN values in entropy calculation
    if np.any(np.isnan(entropy_terms)):
        print("Warning: NaN values detected in entropy calculation")
        entropy_terms = np.nan_to_num(entropy_terms, nan=0.0)
    
    entropy = -np.mean(entropy_terms)
    
    # Final check for NaN result
    if np.isnan(entropy):
        print("Warning: Final entropy is NaN, returning 0.0")
        return 0.0
    
    return float(entropy)

def main():
    args = create_argparser().parse_args()
    
    # Force CPU usage
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    dist_util.setup_dist()
    logger.configure()

    # Create predictions directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger.log(f"Output directory: {args.output_dir}")
    logger.log("Running on CPU (CUDA disabled)")

    logger.log("Creating SegmentationUNet model...")
    
    # Create the SegmentationUNet model directly (matching training configuration)
    model = SegmentationUNet(
        image_size=args.image_size,
        in_channels=args.in_channels,
        model_channels=args.model_channels,
        out_channels=1,  # Binary segmentation
        num_res_blocks=args.num_res_blocks,
        attention_resolutions=args.attention_resolutions,
        dropout=args.dropout,
        channel_mult=args.channel_mult,
        conv_resample=True,
        dims=2,
        use_checkpoint=args.use_checkpoint,
        use_fp16=args.use_fp16,
        num_heads=args.num_heads,
        num_head_channels=args.num_head_channels,
        use_new_attention_order=args.use_new_attention_order,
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
    logger.log(f"Loading SegmentationUNet model from: {args.model_path}")
    try:
        # Try loading with weights_only=False for older checkpoint formats
        checkpoint = th.load(args.model_path, map_location="cpu", weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.log("Loaded from checkpoint format")
        else:
            # Try direct state dict loading
            model.load_state_dict(checkpoint)
            logger.log("Loaded direct state dict")
    except Exception as e:
        logger.log(f"Loading failed: {e}")
        logger.log("Attempting alternative loading method...")
        try:
            # Fallback to dist_util.load_state_dict
            state_dict = dist_util.load_state_dict(args.model_path, map_location="cpu")
            model.load_state_dict(state_dict)
            logger.log("Loaded using dist_util")
        except Exception as e2:
            logger.log(f"All loading methods failed: {e2}")
            raise e2
    
    if args.use_fp16:
        model.convert_to_fp16()
    
    # Ensure model is on CPU
    model = model.cpu()
    model.eval()

    logger.log(f"Model in_channels: {model.in_channels}")
    logger.log(f"Model out_channels: {model.out_channels}")
    logger.log(f"Processing all {len(ds)} images from {args.data_split} set...")

    all_dice_scores = []
    all_soft_dice_scores = []
    all_hausdorff_distances = []
    all_avg_hausdorff_distances = []
    all_entropy = []
    all_results = []  # For CSV output

    # Process each input image
    with th.no_grad():
        for img_idx in range(len(ds)):
            b, mask = ds[img_idx]  # Get single image and mask
            b = b.unsqueeze(0)  # Add batch dimension
            mask = mask.unsqueeze(0)

            # Get filename for this image
            filename = ds.get_filename(img_idx)
            base_filename = os.path.splitext(filename)[0]

            logger.log(f"\n[{img_idx+1}/{len(ds)}] Processing: {filename}")

            # Convert to grayscale if needed
            if b.shape[1] > 1:
                b_gray = b[:, :1, ...]
            else:
                b_gray = b

            # Force CPU usage for all tensors
            conditional_img = b_gray.to("cpu")
            target_mask = mask.to("cpu")


            # Generate prediction - SegmentationUNet takes single channel input directly
            start_time = time.time()
            
            # Forward pass through SegmentationUNet (no timestep needed)
            pred_mask = model(conditional_img)
            
            end_time = time.time()
            logger.log(f"  Inference time: {(end_time - start_time):.4f}s")

            # Save prediction
            pred_mask_sigmoid = th.sigmoid(pred_mask[0, 0, ...]).cpu()
            pred_mask_vis = visualize(pred_mask_sigmoid)
            pred_path = os.path.join(args.output_dir, f"{base_filename}_prediction.png")
            Image.fromarray((pred_mask_vis.numpy() * 255).astype(np.uint8)).save(pred_path)

            # Save binary prediction (thresholded)
            pred_binary = (pred_mask_sigmoid >= args.threshold).float()
            pred_binary_vis = visualize(pred_binary)
            pred_binary_path = os.path.join(args.output_dir, f"{base_filename}_prediction_binary.png")
            Image.fromarray((pred_binary_vis.numpy() * 255).astype(np.uint8)).save(pred_binary_path)
            
            
            # Calculate metrics
            dice = dice_score(pred_mask, target_mask, args.threshold)
            soft_dice = soft_dice_score(pred_mask, target_mask)
            hd = hausdorff_distance(pred_mask, target_mask, args.threshold)
            ahd = average_hausdorff_distance(pred_mask, target_mask, args.threshold)
            entropy = calculate_entropy(pred_mask)

            all_dice_scores.append(dice)
            all_soft_dice_scores.append(soft_dice)
            all_hausdorff_distances.append(hd)
            all_avg_hausdorff_distances.append(ahd)
            all_entropy.append(entropy)

            # Store results for CSV
            all_results.append({
                'file': base_filename,
                'dice': dice,
                'soft_dice': soft_dice,
                'hausdorff': hd,
                'avg_hausdorff': ahd,
                'entropy': entropy
            })

            logger.log(f"  DICE score: {dice:.4f}")
            logger.log(f"  Soft DICE score: {soft_dice:.4f}")
            logger.log(f"  Hausdorff distance: {hd:.2f} pixels")
            logger.log(f"  Avg Hausdorff distance: {ahd:.2f} pixels")



    # Compute and log final statistics
    if all_dice_scores:
        mean_dice = np.mean(all_dice_scores)
        std_dice = np.std(all_dice_scores)
        median_dice = np.median(all_dice_scores)
        min_dice = np.min(all_dice_scores)
        max_dice = np.max(all_dice_scores)

        mean_soft_dice = np.mean(all_soft_dice_scores)
        std_soft_dice = np.std(all_soft_dice_scores)
        median_soft_dice = np.median(all_soft_dice_scores)
        min_soft_dice = np.min(all_soft_dice_scores)
        max_soft_dice = np.max(all_soft_dice_scores)

        mean_hd = np.mean(all_hausdorff_distances)
        std_hd = np.std(all_hausdorff_distances)
        median_hd = np.median(all_hausdorff_distances)
        min_hd = np.min(all_hausdorff_distances)
        max_hd = np.max(all_hausdorff_distances)

        mean_ahd = np.mean(all_avg_hausdorff_distances)
        std_ahd = np.std(all_avg_hausdorff_distances)
        median_ahd = np.median(all_avg_hausdorff_distances)

        logger.log(f"\n" + "="*60)
        logger.log(f"FINAL RESULTS")
        logger.log(f"="*60)
        logger.log(f"Processed {len(all_dice_scores)} images")
        logger.log(f"\nDICE Score:")
        logger.log(f"  Mean ± Std: {mean_dice:.4f} ± {std_dice:.4f}")
        logger.log(f"  Median: {median_dice:.4f}")
        logger.log(f"  Range: [{min_dice:.4f}, {max_dice:.4f}]")
        logger.log(f"\nSoft DICE Score:")
        logger.log(f"  Mean ± Std: {mean_soft_dice:.4f} ± {std_soft_dice:.4f}")
        logger.log(f"  Median: {median_soft_dice:.4f}")
        logger.log(f"  Range: [{min_soft_dice:.4f}, {max_soft_dice:.4f}]")
        logger.log(f"\nHausdorff Distance (pixels):")
        logger.log(f"  Mean ± Std: {mean_hd:.2f} ± {std_hd:.2f}")
        logger.log(f"  Median: {median_hd:.2f}")
        logger.log(f"  Range: [{min_hd:.2f}, {max_hd:.2f}]")
        logger.log(f"\nAverage Hausdorff Distance (pixels):")
        logger.log(f"  Mean ± Std: {mean_ahd:.2f} ± {std_ahd:.2f}")
        logger.log(f"  Median: {median_ahd:.2f}")
        logger.log(f"="*60)
        logger.log(f"\nAll predictions saved to: {args.output_dir}")

        # Save detailed results to CSV
        csv_path = os.path.join(args.output_dir, "inference_results.csv")
        df = pd.DataFrame(all_results)
        df.to_csv(csv_path, index=False)
        logger.log(f"Detailed results saved to: {csv_path}")

        # Save summary statistics to TXT
        summary_path = os.path.join(args.output_dir, "inference_results_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("UNET INFERENCE RESULTS SUMMARY\n")
            f.write("="*60 + "\n")
            f.write(f"Model: {args.model_path}\n")
            f.write(f"Dataset: {args.data_dir}/{args.data_split}\n")
            f.write(f"Number of images evaluated: {len(all_dice_scores)}\n")
            f.write(f"Threshold: {args.threshold}\n\n")
            f.write("DICE Coefficient:\n")
            f.write(f"  Mean: {mean_dice:.4f}\n")
            f.write(f"  Std:  {std_dice:.4f}\n")
            f.write(f"  Median: {median_dice:.4f}\n")
            f.write(f"  Min:  {min_dice:.4f}\n")
            f.write(f"  Max:  {max_dice:.4f}\n\n")
            f.write("Soft DICE Coefficient:\n")
            f.write(f"  Mean: {mean_soft_dice:.4f}\n")
            f.write(f"  Std:  {std_soft_dice:.4f}\n")
            f.write(f"  Median: {median_soft_dice:.4f}\n")
            f.write(f"  Min:  {min_soft_dice:.4f}\n")
            f.write(f"  Max:  {max_soft_dice:.4f}\n\n")
            f.write("Hausdorff Distance:\n")
            f.write(f"  Mean: {mean_hd:.2f}\n")
            f.write(f"  Std:  {std_hd:.2f}\n")
            f.write(f"  Median: {median_hd:.2f}\n")
            f.write(f"  Min:  {min_hd:.2f}\n")
            f.write(f"  Max:  {max_hd:.2f}\n\n")
            f.write("Average Hausdorff Distance:\n")
            f.write(f"  Mean: {mean_ahd:.2f}\n")
            f.write(f"  Std:  {std_ahd:.2f}\n")
            f.write(f"  Median: {median_ahd:.2f}\n")
            f.write("="*60 + "\n")
        logger.log(f"Summary saved to: {summary_path}")

        # Also save old format for backwards compatibility
        stats_path = os.path.join(args.output_dir, "inference_statistics.txt")
        with open(stats_path, 'w') as f:
            f.write(f"UNet Inference Results\n")
            f.write(f"=====================\n")
            f.write(f"Model: {args.model_path}\n")
            f.write(f"Dataset: {args.data_dir}/{args.data_split}\n")
            f.write(f"Images processed: {len(all_dice_scores)}\n")
            f.write(f"Threshold: {args.threshold}\n")
            f.write(f"\n")
            f.write(f"DICE Statistics:\n")
            f.write(f"Mean: {mean_dice:.4f}\n")
            f.write(f"Std:  {std_dice:.4f}\n")
            f.write(f"Min:  {min_dice:.4f}\n")
            f.write(f"Max:  {max_dice:.4f}\n")
            f.write(f"\n")
            f.write(f"Soft DICE Statistics:\n")
            f.write(f"Mean: {mean_soft_dice:.4f}\n")
            f.write(f"Std:  {std_soft_dice:.4f}\n")
            f.write(f"Min:  {min_soft_dice:.4f}\n")
            f.write(f"Max:  {max_soft_dice:.4f}\n")
            f.write(f"\n")
            f.write(f"Hausdorff Distance Statistics:\n")
            f.write(f"Mean: {mean_hd:.2f}\n")
            f.write(f"Std:  {std_hd:.2f}\n")
            f.write(f"Min:  {min_hd:.2f}\n")
            f.write(f"Max:  {max_hd:.2f}\n")
            f.write(f"\n")
            f.write(f"Individual results:\n")
            for i, result in enumerate(all_results):
                f.write(f"{result['file']}: DICE={result['dice']:.4f}, Soft_DICE={result['soft_dice']:.4f}, HD={result['hausdorff']:.2f}, AHD={result['avg_hausdorff']:.2f}\n")


def create_argparser():
    dataset = "Shen"
    defaults = dict(
        data_dir="/home/christian/ATIA/new_data_128/combined/combined",  # Updated to existing data
        data_split=f"test",  # Can be "train", "val", or "test"
        is_text_file=True,  # Whether to use .txt file for data loading
        output_dir=f"unet_predictions",  # Output directory for predictions
        model_path="/home/christian/ATIA/results/UNet_small_run5/best_model.pt",  # Path to SegmentationUNet model
        threshold=0.5,  # Threshold for binary prediction
        save_tensors=False,  # Whether to save .pt files
        save_comparison=False,  # Whether to save comparison figures
        
        # Model architecture (matching train_segmentation.py defaults)
        image_size=128,
        in_channels=1,  # Grayscale input
        model_channels=64,
        num_res_blocks=1,
        attention_resolutions=[8,16],
        channel_mult=[1, 1, 2, 3, 4],
        dropout=0.1,
        num_heads=4,
        num_head_channels=-1,
        use_new_attention_order=False,
        use_checkpoint=False,
        use_fp16=False,
    )
    
    parser = argparse.ArgumentParser()
    
    # Add arguments manually
    for k, v in defaults.items():
        v_type = type(v)
        if v is None:
            v_type = str
        elif isinstance(v, bool):
            if v:
                parser.add_argument(f"--{k}", default=v, action='store_true')
            else:
                parser.add_argument(f"--{k}", default=v, action='store_true')
        elif isinstance(v, list):
            parser.add_argument(f"--{k}", default=v, type=type(v[0]), nargs='+')
        else:
            parser.add_argument(f"--{k}", default=v, type=v_type)
    
    return parser


if __name__ == "__main__":
    main()