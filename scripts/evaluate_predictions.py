"""
Evaluate predictions against ground truth masks.
Computes DICE score and Hausdorff distance.
"""

import argparse
import os
import sys
sys.path.append(".")
import numpy as np
import torch as th
from PIL import Image
from scipy.spatial.distance import directed_hausdorff
from pathlib import Path
import pandas as pd
from tqdm import tqdm


def load_image_or_tensor(path):
    """Load image from either .png or .pt file."""
    if path.endswith('.pt'):
        tensor = th.load(path, map_location='cpu')
        if isinstance(tensor, th.Tensor):
            # Handle different tensor shapes
            if tensor.ndim == 4:  # (B, C, H, W)
                return tensor[0, 0].numpy()
            elif tensor.ndim == 3:  # (C, H, W)
                return tensor[0].numpy()
            elif tensor.ndim == 2:  # (H, W)
                return tensor.numpy()
        return tensor
    else:
        # Load image and normalize to [0, 1]
        img = np.array(Image.open(path).convert('L'))
        return img.astype(np.float32) / 255.0


def dice_score(pred, target, threshold=0.5):
    """
    Compute DICE score between prediction and target.

    Args:
        pred: Prediction mask (continuous values)
        target: Ground truth mask (binary or continuous)
        threshold: Threshold to binarize predictions

    Returns:
        DICE score (0-1, higher is better)
    """
    # Binarize
    pred_binary = (pred >= threshold).astype(np.float32)
    target_binary = (target >= threshold).astype(np.float32)

    # Compute DICE
    intersection = np.sum(pred_binary * target_binary)
    union = np.sum(pred_binary) + np.sum(target_binary)

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    dice = (2.0 * intersection) / union
    return dice


def hausdorff_distance(pred, target, threshold=0.5):
    """
    Compute Hausdorff distance between prediction and target.

    Args:
        pred: Prediction mask (continuous values)
        target: Ground truth mask (binary or continuous)
        threshold: Threshold to binarize predictions

    Returns:
        Hausdorff distance (lower is better)
    """
    # Binarize
    pred_binary = (pred >= threshold).astype(np.uint8)
    target_binary = (target >= threshold).astype(np.uint8)

    # Get boundary points
    pred_points = np.argwhere(pred_binary > 0)
    target_points = np.argwhere(target_binary > 0)

    # Handle empty masks
    if len(pred_points) == 0 or len(target_points) == 0:
        if len(pred_points) == 0 and len(target_points) == 0:
            return 0.0
        else:
            # Return diagonal of image as worst case
            return np.sqrt(pred.shape[0]**2 + pred.shape[1]**2)

    # Compute Hausdorff distance (max of directed distances)
    hd_1 = directed_hausdorff(pred_points, target_points)[0]
    hd_2 = directed_hausdorff(target_points, pred_points)[0]
    hd = max(hd_1, hd_2)

    return hd


def average_hausdorff_distance(pred, target, threshold=0.5):
    """
    Compute Average Hausdorff distance between prediction and target.

    Args:
        pred: Prediction mask (continuous values)
        target: Ground truth mask (binary or continuous)
        threshold: Threshold to binarize predictions

    Returns:
        Average Hausdorff distance (lower is better)
    """
    # Binarize
    pred_binary = (pred >= threshold).astype(np.uint8)
    target_binary = (target >= threshold).astype(np.uint8)

    # Get boundary points
    pred_points = np.argwhere(pred_binary > 0)
    target_points = np.argwhere(target_binary > 0)

    # Handle empty masks
    if len(pred_points) == 0 or len(target_points) == 0:
        if len(pred_points) == 0 and len(target_points) == 0:
            return 0.0
        else:
            return np.sqrt(pred.shape[0]**2 + pred.shape[1]**2)

    # Compute Average Hausdorff distance (average of directed distances)
    hd_1 = directed_hausdorff(pred_points, target_points)[0]
    hd_2 = directed_hausdorff(target_points, pred_points)[0]
    ahd = (hd_1 + hd_2) / 2.0

    return ahd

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

def evaluate_single(pred_path, target_path, threshold=0.5):
    """
    Evaluate a single prediction against ground truth.

    Args:
        pred_path: Path to prediction mask
        target_path: Path to ground truth mask
        threshold: Threshold for binarization

    Returns:
        Dictionary with metrics
    """
    # Load masks
    pred = load_image_or_tensor(pred_path)
    target = load_image_or_tensor(target_path)

    # Compute metrics
    dice = dice_score(pred, target, threshold)
    hd = hausdorff_distance(pred, target, threshold)
    ahd = average_hausdorff_distance(pred, target, threshold)

    return {
        'dice': dice,
        'hausdorff': hd,
        'avg_hausdorff': ahd,
    }


def evaluate_directory_with_masks(pred_dir, masks_dir, threshold=0.5, output_file=None, verbose=True):
    """
    Evaluate all predictions in a directory against ground truth masks.

    Args:
        pred_dir: Directory containing prediction files (*_mean.png)
        masks_dir: Directory containing ground truth mask files
        threshold: Threshold for binarization
        output_file: Optional path to save detailed results as CSV
        verbose: Print per-sample results

    Returns:
        Dictionary with aggregated metrics
    """
    pred_dir = Path(pred_dir)
    masks_dir = Path(masks_dir)

    # Find all prediction files ending with _mean.png
    pred_files = sorted(pred_dir.glob("*_mean.png"))

    if len(pred_files) == 0:
        print(f"No prediction files (*_mean.png) found in {pred_dir}")
        return None

    print(f"Found {len(pred_files)} prediction files\n")

    results = []

    # Evaluate each prediction
    for pred_file in tqdm(pred_files, desc="Evaluating"):
        # Get the base filename without _mean.png
        base_name = pred_file.stem.replace("_mean", "")
        mask_file = masks_dir / f"{base_name}.png"

        if not mask_file.exists():
            print(f"Warning: Ground truth mask not found for {pred_file.name}")
            continue

        # Load prediction and ground truth
        pred = load_image_or_tensor(str(pred_file))
        gt_mask = load_image_or_tensor(str(mask_file))

        # Check if masks have the same shape
        if pred.shape != gt_mask.shape:
            print(f"Warning: Shape mismatch for {pred_file.name}: "
                  f"pred {pred.shape} vs gt {gt_mask.shape}")
            continue

        # Compute metrics
        dice = dice_score(pred, gt_mask, threshold)
        hd = hausdorff_distance(pred, gt_mask, threshold)
        ahd = average_hausdorff_distance(pred, gt_mask, threshold)
        soft_dice = soft_dice_score(th.tensor(pred), th.tensor(gt_mask))

        results.append({
            'file': base_name,
            'dice': dice,
            'hausdorff': hd,
            'avg_hausdorff': ahd,
            'soft_dice': soft_dice,
        })

        if verbose:
            print(f"  {base_name}")
            print(f"    DICE: {dice:.4f}")
            print(f"    Hausdorff: {hd:.2f} pixels")
            print(f"    Avg Hausdorff: {ahd:.2f} pixels")

    # Compute aggregate statistics
    if len(results) == 0:
        print("No valid predictions were evaluated.")
        return None

    dice_scores = [r['dice'] for r in results]
    hd_scores = [r['hausdorff'] for r in results]
    ahd_scores = [r['avg_hausdorff'] for r in results]
    soft_dice_scores = [r['soft_dice'] for r in results]

    aggregate = {
        'num_samples': len(results),
        'dice_mean': np.mean(dice_scores),
        'dice_std': np.std(dice_scores),
        'dice_median': np.median(dice_scores),
        'dice_min': np.min(dice_scores),
        'dice_max': np.max(dice_scores),
        'soft_dice_mean': np.mean(soft_dice_scores),
        'soft_dice_std': np.std(soft_dice_scores),
        'soft_dice_median': np.median(soft_dice_scores),
        'soft_dice_min': np.min(soft_dice_scores),
        'soft_dice_max': np.max(soft_dice_scores),
        'hausdorff_mean': np.mean(hd_scores),
        'hausdorff_std': np.std(hd_scores),
        'hausdorff_median': np.median(hd_scores),
        'hausdorff_min': np.min(hd_scores),
        'hausdorff_max': np.max(hd_scores),
        'avg_hausdorff_mean': np.mean(ahd_scores),
        'avg_hausdorff_std': np.std(ahd_scores),
        'avg_hausdorff_median': np.median(ahd_scores),
        'results': results,
    }

    # Save results if output file is specified
    if output_file:
        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"\nDetailed results saved to: {output_file}")

        # Also save summary statistics
        summary_file = str(output_file).replace('.csv', '_summary.txt')
        with open(summary_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("EVALUATION RESULTS SUMMARY\n")
            f.write("="*60 + "\n")
            f.write(f"Number of images evaluated: {aggregate['num_samples']}\n\n")
            f.write("DICE Coefficient:\n")
            f.write(f"  Mean: {aggregate['dice_mean']:.4f}\n")
            f.write(f"  Std:  {aggregate['dice_std']:.4f}\n")
            f.write(f"  Median: {aggregate['dice_median']:.4f}\n")
            f.write(f"  Min:  {aggregate['dice_min']:.4f}\n")
            f.write(f"  Max:  {aggregate['dice_max']:.4f}\n\n")
            f.write("Soft DICE Coefficient:\n")
            f.write(f"  Mean: {aggregate['soft_dice_mean']:.4f}\n")
            f.write(f"  Std:  {aggregate['soft_dice_std']:.4f}\n")
            f.write(f"  Median: {aggregate['soft_dice_median']:.4f}\n")
            f.write(f"  Min:  {aggregate['soft_dice_min']:.4f}\n")
            f.write(f"  Max:  {aggregate['soft_dice_max']:.4f}\n\n")
            f.write("Hausdorff Distance:\n")
            f.write(f"  Mean: {aggregate['hausdorff_mean']:.2f}\n")
            f.write(f"  Std:  {aggregate['hausdorff_std']:.2f}\n")
            f.write(f"  Median: {aggregate['hausdorff_median']:.2f}\n")
            f.write(f"  Min:  {aggregate['hausdorff_min']:.2f}\n")
            f.write(f"  Max:  {aggregate['hausdorff_max']:.2f}\n\n")
            f.write("Average Hausdorff Distance:\n")
            f.write(f"  Mean: {aggregate['avg_hausdorff_mean']:.2f}\n")
            f.write(f"  Std:  {aggregate['avg_hausdorff_std']:.2f}\n")
            f.write(f"  Median: {aggregate['avg_hausdorff_median']:.2f}\n")
            f.write("="*60 + "\n")
        print(f"Summary saved to: {summary_file}")

    return aggregate


def evaluate_directory(pred_dir, data_dir, data_split='val', threshold=0.5, verbose=True):
    """
    Evaluate all predictions in a directory against ground truth from dataset.
    DEPRECATED: Use evaluate_directory_with_masks instead for direct mask comparison.

    Args:
        pred_dir: Directory containing prediction files (*_mean.png or *_mean.pt)
        data_dir: Directory containing the dataset
        data_split: Which split to use (train/val/test)
        threshold: Threshold for binarization
        verbose: Print per-sample results

    Returns:
        Dictionary with aggregated metrics
    """
    try:
        from guided_diffusion.LungLoader import MyImageDataset
    except ImportError:
        print("Error: guided_diffusion.LungLoader not available")
        print("Use evaluate_directory_with_masks instead for direct mask comparison")
        return None

    # Load dataset to get ground truth
    ds = MyImageDataset(data_dir, data_split=data_split, is_text_file=True)

    results = []

    # Find all prediction files
    pred_files = sorted([f for f in os.listdir(pred_dir) if '_mean' in f and (f.endswith('.png') or f.endswith('.pt'))])

    if len(pred_files) == 0:
        print(f"No prediction files found in {pred_dir}")
        return None

    print(f"Found {len(pred_files)} prediction files")
    print(f"Dataset has {len(ds)} samples\n")

    # Evaluate each prediction
    for i, pred_file in enumerate(pred_files):
        pred_path = os.path.join(pred_dir, pred_file)

        # Get corresponding ground truth from dataset
        if i >= len(ds):
            print(f"Warning: More predictions than ground truth samples, skipping {pred_file}")
            break

        _, gt_mask = ds[i]  # Returns (image, mask)
        gt_mask = gt_mask.squeeze().numpy()  # Convert to numpy

        # Load prediction
        pred = load_image_or_tensor(pred_path)

        # Compute metrics
        dice = dice_score(pred, gt_mask, threshold)
        soft_dice = soft_dice_score(th.tensor(pred), th.tensor(gt_mask))
        hd = hausdorff_distance(pred, gt_mask, threshold)
        ahd = average_hausdorff_distance(pred, gt_mask, threshold)

        results.append({
            'file': pred_file,
            'dice': dice,
            'soft_dice': soft_dice,
            'hausdorff': hd,
            'avg_hausdorff': ahd,
        })

        if verbose:
            print(f"{i+1}. {pred_file}")
            print(f"   DICE: {dice:.4f}")
            print(f"   Hausdorff: {hd:.2f} pixels")
            print(f"   Avg Hausdorff: {ahd:.2f} pixels")

    # Compute aggregate statistics
    if len(results) > 0:
        dice_scores = [r['dice'] for r in results]
        hd_scores = [r['hausdorff'] for r in results]
        ahd_scores = [r['avg_hausdorff'] for r in results]
        soft_dice_scores = [r['soft_dice'] for r in results]

        aggregate = {
            'num_samples': len(results),
            'dice_mean': np.mean(dice_scores),
            'dice_std': np.std(dice_scores),
            'dice_median': np.median(dice_scores),
            'dice_min': np.min(dice_scores),
            'dice_max': np.max(dice_scores),
            'soft_dice_mean': np.mean(soft_dice_scores),
            'soft_dice_std': np.std(soft_dice_scores),
            'soft_dice_median': np.median(soft_dice_scores),
            'soft_dice_min': np.min(soft_dice_scores),
            'soft_dice_max': np.max(soft_dice_scores),
            'hausdorff_mean': np.mean(hd_scores),
            'hausdorff_std': np.std(hd_scores),
            'hausdorff_median': np.median(hd_scores),
            'hausdorff_min': np.min(hd_scores),
            'hausdorff_max': np.max(hd_scores),
            'avg_hausdorff_mean': np.mean(ahd_scores),
            'avg_hausdorff_std': np.std(ahd_scores),
            'avg_hausdorff_median': np.median(ahd_scores),
            'results': results,
        }

        return aggregate

    return None


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate DDPM predictions against ground truth masks. '
                    'Computes DICE score and Hausdorff distance.'
    )
    parser.add_argument('--pred-dir', type=str, required=True,
                        help='Directory containing prediction files (*_mean.png)')
    parser.add_argument('--masks-dir', type=str,
                        default='new_data_128/combined/combined/mask',
                        help='Directory containing ground truth masks (default: new_data_128/combined/combined/mask)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binarizing predictions (default: 0.5)')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to CSV file')
    parser.add_argument('--pred-file', type=str, default=None,
                        help='Evaluate single prediction file (provide full path)')
    parser.add_argument('--target-file', type=str, default=None,
                        help='Target file for single prediction (provide full path)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print per-sample results')

    args = parser.parse_args()

    # Single file evaluation
    if args.pred_file and args.target_file:
        print("="*60)
        print("EVALUATING SINGLE PREDICTION")
        print("="*60)
        print(f"Prediction: {args.pred_file}")
        print(f"Target: {args.target_file}")
        print(f"Threshold: {args.threshold}\n")

        metrics = evaluate_single(args.pred_file, args.target_file, args.threshold)

        print("Results:")
        print(f"  DICE Score: {metrics['dice']:.4f}")
        print(f"  Hausdorff Distance: {metrics['hausdorff']:.2f} pixels")
        print(f"  Average Hausdorff Distance: {metrics['avg_hausdorff']:.2f} pixels")

    # Directory evaluation with masks
    else:
        print("="*60)
        print("EVALUATING DDPM PREDICTIONS")
        print("="*60)
        print(f"Prediction directory: {args.pred_dir}")
        print(f"Masks directory: {args.masks_dir}")
        print(f"Threshold: {args.threshold}\n")

        aggregate = evaluate_directory_with_masks(
            args.pred_dir,
            args.masks_dir,
            args.threshold,
            args.output,
            args.verbose
        )

        if aggregate:
            print("\n" + "="*60)
            print("AGGREGATE STATISTICS")
            print("="*60)
            print(f"Number of samples: {aggregate['num_samples']}")
            print(f"\nDICE Score:")
            print(f"  Mean ± Std: {aggregate['dice_mean']:.4f} ± {aggregate['dice_std']:.4f}")
            print(f"  Median: {aggregate['dice_median']:.4f}")
            print(f"  Range: [{aggregate['dice_min']:.4f}, {aggregate['dice_max']:.4f}]")
            print(f"\nSoft DICE Score:")
            print(f"  Mean ± Std: {aggregate['soft_dice_mean']:.4f} ± {aggregate['soft_dice_std']:.4f}")
            print(f"  Median: {aggregate['soft_dice_median']:.4f}")
            print(f"  Range: [{aggregate['soft_dice_min']:.4f}, {aggregate['soft_dice_max']:.4f}]")
            print(f"\nHausdorff Distance (pixels):")
            print(f"  Mean ± Std: {aggregate['hausdorff_mean']:.2f} ± {aggregate['hausdorff_std']:.2f}")
            print(f"  Median: {aggregate['hausdorff_median']:.2f}")
            print(f"  Range: [{aggregate['hausdorff_min']:.2f}, {aggregate['hausdorff_max']:.2f}]")
            print(f"\nAverage Hausdorff Distance (pixels):")
            print(f"  Mean ± Std: {aggregate['avg_hausdorff_mean']:.2f} ± {aggregate['avg_hausdorff_std']:.2f}")
            print(f"  Median: {aggregate['avg_hausdorff_median']:.2f}")
            print("="*60)


if __name__ == "__main__":
    main()
