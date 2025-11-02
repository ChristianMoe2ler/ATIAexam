#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import os
import random


# # Training loss

# In[2]:


import tensorboard
from tensorboard.backend.event_processing import event_accumulator


# In[3]:


def load_tensorboard_logs(log_dir):
    """Load scalar data from TensorBoard event files."""
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    # Get available scalar tags
    available_tags = ea.Tags()['scalars']
    print(f"Available tags in {log_dir}: {available_tags}")

    data = {}
    for tag in available_tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = {'steps': np.array(steps), 'values': np.array(values)}

    return data


# In[5]:


DDPM_runs = [
    load_tensorboard_logs("results/DDPM_run1/events.out.tfevents.1760355484.f269f8ab5c41.1194.0"),
    load_tensorboard_logs("results/DDPM_run2/events.out.tfevents.1760366049.0f03f30917ac.811.0"),
    load_tensorboard_logs("results/DDPM_run3/events.out.tfevents.1760531311.045591afc13f.1329.0"),
    load_tensorboard_logs("results/DDPM_run4/events.out.tfevents.1760622107.a0cd96b9b6a6.1888 (1).0"),
    load_tensorboard_logs("results/DDPM_run5/events.out.tfevents.1760631040.e566f66724e1.1165.0"),
]


# In[6]:


cutoff_train_idx  = 164
cutoff_val_idx    = 49

train_loss = np.zeros((5, cutoff_train_idx))
val_loss = np.zeros((5, cutoff_val_idx))

for i, run in enumerate(DDPM_runs):
    train_loss[i] = run['mse']['values'][:cutoff_train_idx]
    val_loss[i] = run['val_loss']['values'][:cutoff_val_idx]


# Plotting the mean and std deviation of training and validation loss in the same plot
plt.figure(figsize=(10, 6))

# Training Loss
mean_train_loss = np.mean(train_loss, axis=0)
std_train_loss = np.std(train_loss, axis=0)

# Validation Loss
mean_val_loss = np.mean(val_loss, axis=0)
std_val_loss = np.std(val_loss, axis=0)

# Create x-axis for validation that aligns with training steps
# If validation happens every few training steps, we need to spread it out
val_x_indices = np.linspace(0, cutoff_train_idx-1, cutoff_val_idx).astype(int)

plt.plot(mean_train_loss, label='Mean Training MSE Loss', color='blue')
plt.fill_between(range(cutoff_train_idx),
                 mean_train_loss - std_train_loss,
                 mean_train_loss + std_train_loss,
                 color='blue', alpha=0.2)
plt.plot(val_x_indices, mean_val_loss, label='Mean Validation Loss', color='orange', marker='o', markersize=3)
plt.fill_between(val_x_indices,
                 mean_val_loss - std_val_loss,
                 mean_val_loss + std_val_loss,
                 color='orange', alpha=0.2)
plt.xlabel('Iterations (x50)')
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.ylabel('Loss')
plt.yscale('log')
plt.title('Mean Training and Validation Loss with Std Deviation')
plt.legend()
plt.tight_layout()
plt.show()


# ## UNET plotting

# In[7]:


UNET_runs = [
    load_tensorboard_logs("results/UNet_small_run1/events.out.tfevents.1761649060.7bb6efa259af.2206.0"),
    load_tensorboard_logs("results/UNet_small_run2/events.out.tfevents.1761678449.745cb5296504.2261.0"),
    load_tensorboard_logs("results/UNet_small_run3/events.out.tfevents.1761744122.1d7e26fbc635.1546.0"),
    load_tensorboard_logs("results/UNet_small_run4/events.out.tfevents.1761754917.27b1a8f5a365.2957.0"),
    load_tensorboard_logs("results/UNet_small_run5/events.out.tfevents.1761812957.dcee758220b8.1785.0")
]


# In[8]:


cutoff_train_idx  = 512
cutoff_val_idx    = 30

train_loss = np.zeros((len(UNET_runs), cutoff_train_idx))
val_loss = np.zeros((len(UNET_runs), cutoff_val_idx))
train_dice = np.zeros((len(UNET_runs), cutoff_train_idx))
val_dice = np.zeros((len(UNET_runs), cutoff_val_idx))

for i, run in enumerate(UNET_runs):
    train_loss[i] = run['train/batch_loss']['values'][:cutoff_train_idx]
    val_loss[i] = run['epoch/val_loss']['values'][:cutoff_val_idx]
    
    train_dice[i] = run['train/batch_dice']['values'][:cutoff_train_idx]
    val_dice[i] = run['epoch/val_dice']['values'][:cutoff_val_idx]
    

# Plotting the mean and std deviation of training and validation loss in the same plot
plt.figure(figsize=(10, 6))

# Training Loss
mean_train_loss = np.mean(train_loss, axis=0)
std_train_loss = np.std(train_loss, axis=0)
mean_train_dice = np.mean(train_dice, axis=0)
std_train_dice = np.std(train_dice, axis=0)

# Validation Loss
mean_val_loss = np.mean(val_loss, axis=0)
std_val_loss = np.std(val_loss, axis=0)
mean_val_dice = np.mean(val_dice, axis=0)
std_val_dice = np.std(val_dice, axis=0)

# Create x-axis for validation that aligns with training steps
# If validation happens every few training steps, we need to spread it out
val_x_indices = np.linspace(16, cutoff_train_idx-1, cutoff_val_idx).astype(int)

plt.plot(mean_train_loss, label='Mean Training Loss', color='blue')
plt.fill_between(range(cutoff_train_idx),
                 mean_train_loss - std_train_loss,
                 mean_train_loss + std_train_loss,
                 color='blue', alpha=0.2)
plt.plot(val_x_indices, mean_val_loss, label='Mean Validation Loss', color='orange', marker='o', markersize=3)
plt.fill_between(val_x_indices,
                 mean_val_loss - std_val_loss,
                 mean_val_loss + std_val_loss,
                 color='orange', alpha=0.2)


plt.plot(mean_train_dice, label='Mean Training DICE', color='green')
plt.fill_between(range(cutoff_train_idx),
                 mean_train_dice - std_train_dice,
                 mean_train_dice + std_train_dice,
                 color='green', alpha=0.2)
plt.plot(val_x_indices, mean_val_dice, label='Mean Validation DICE', color='red', marker='o', markersize=3)
plt.fill_between(val_x_indices,
                 mean_val_dice - std_val_dice,
                 mean_val_dice + std_val_dice,
                 color='red', alpha=0.2)

plt.xlabel('Iterations (x10)')
plt.ylabel('Loss/DICE')
plt.title('UNET Training and Validation Loss/DICE with Std Deviation')
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.legend()
plt.tight_layout()
plt.show()


# # DDPM - prediction

# In[9]:


get_ipython().system('pip install scikit-learn')


# In[10]:


sample = "00006937_d009d61f"
img = plt.imread(f"new_data_128/combined/combined/img/{sample}.png")
pred = plt.imread(f"unet_predictions/{sample}_prediction.png")
pred_binary = plt.imread(f"unet_predictions/{sample}_prediction_binary.png")

# display image and predicitons
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
fig.suptitle(f'DDPM Results for Sample: {sample}', fontsize=16, fontweight='bold')

# Input image
axes[0].imshow(img, cmap='gray')
axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
axes[0].axis('off')

# Ground truth mask
axes[1].imshow(pred_binary, cmap='gray')
axes[1].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
axes[1].axis('off')

# DDPM prediction (soft)
axes[2].imshow(pred, cmap='gray')
axes[2].set_title('DDPM Prediction (Soft)', fontsize=12, fontweight='bold')
axes[2].axis('off')

# Adjust layout to prevent overlap
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()


# In[3]:


# Combined visualization of three samples from different datasets
samples = [
    {
        "name": "00006937_d009d61f",
        "dataset": "Darwin",
        "pred_dir": "predictions/predictions_run1Darwin"
    },
    {
        "name": "CHNCXR_0097_0", 
        "dataset": "Shenzhen",
        "pred_dir": "predictions/predictions_run1Shen"
    },
    {
        "name": "MCUCXR_0294_1",
        "dataset": "Montgomery", 
        "pred_dir": "predictions/predictions_run1Mont"
    }
]

# Create a large figure with 3 rows (samples) and 5 columns (visualizations)
fig, axes = plt.subplots(3, 5, figsize=(18, 10))

for row, sample_info in enumerate(samples):
    sample = sample_info["name"]
    dataset = sample_info["dataset"]
    pred_dir = sample_info["pred_dir"]
    
    # Define paths
    pred_path = f"{pred_dir}/{sample}_mean.png"
    std_path = f"{pred_dir}/{sample}_std.png"
    input_path = f"{pred_dir}/{sample}_input.png"
    GT_path = f"new_data_128/combined/combined/mask/{sample}.png"
    
    # Load all images
    input_img = plt.imread(input_path)
    gt_mask = plt.imread(GT_path)
    prediction = plt.imread(pred_path)
    std_deviation = plt.imread(std_path)
    
    # Create binary thresholded prediction
    binary_prediction = (prediction > 0.5).astype(np.float32)
    
    # Row label
    axes[row, 0].text(-0.1, 0.5, f'{dataset}', 
                      transform=axes[row, 0].transAxes, 
                      fontsize=11, fontweight='bold', 
                      rotation=90, verticalalignment='center',
                      horizontalalignment='right')
    
    # Input image
    axes[row, 0].imshow(input_img, cmap='gray')
    if row == 0:
        axes[row, 0].set_title('Input Image', fontsize=12, fontweight='bold')
    axes[row, 0].axis('off')
    
    # Ground truth mask
    axes[row, 1].imshow(gt_mask, cmap='gray')
    if row == 0:
        axes[row, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[row, 1].axis('off')
    
    # DDPM prediction (soft)
    axes[row, 2].imshow(prediction, cmap='gray')
    if row == 0:
        axes[row, 2].set_title('DDPM Prediction\n(Soft)', fontsize=12, fontweight='bold')
    axes[row, 2].axis('off')
    
    # DDPM prediction (binary)
    axes[row, 3].imshow(binary_prediction, cmap='gray')
    if row == 0:
        axes[row, 3].set_title('DDPM Prediction\n(Binary)', fontsize=12, fontweight='bold')
    axes[row, 3].axis('off')
    
    # Standard deviation
    im_std = axes[row, 4].imshow(std_deviation, cmap='viridis')
    if row == 0:
        axes[row, 4].set_title('Prediction\nUncertainty', fontsize=12, fontweight='bold')
    axes[row, 4].axis('off')
    
    # Add colorbar only for the top row

    cbar = plt.colorbar(im_std, ax=axes[row, 4], shrink=0.8)
    cbar.set_label('Standard Deviation', rotation=270, labelpad=15)
    
    # Calculate and display metrics for each sample
    from sklearn.metrics import jaccard_score   
    from scipy.spatial.distance import directed_hausdorff
    
    # Convert to binary for metrics calculation
    gt_binary = (gt_mask > 0.5).astype(int).flatten()
    pred_binary = (prediction > 0.5).astype(int).flatten()
    
    # Calculate DICE coefficient
    intersection = np.sum(gt_binary * pred_binary)
    dice_coeff = (2.0 * intersection) / (np.sum(gt_binary) + np.sum(pred_binary)) if (np.sum(gt_binary) + np.sum(pred_binary)) > 0 else 0
    
    # Calculate hausdorff
    # Find coordinates of foreground pixels in ground truth and prediction
    gt_coords = np.column_stack(np.where(gt_binary.reshape(prediction.shape) > 0))
    pred_coords = np.column_stack(np.where(pred_binary.reshape(prediction.shape) > 0))

    # If either mask is empty, set hausdorff to zero
    if gt_coords.size == 0 or pred_coords.size == 0:
        hausdorff = 128
    else:
        hausdorff = max(
            directed_hausdorff(gt_coords, pred_coords)[0],
            directed_hausdorff(pred_coords, gt_coords)[0]
        )
    
    # Calculate mean uncertainty in predicted region
    pred_mask = prediction > 0.5
    mean_uncertainty = np.mean(std_deviation[pred_mask]) if np.any(pred_mask) else 0
    

# Adjust layout for tighter spacing with even vertical spacing
plt.tight_layout(rect=[0, 0.01, 1, 0.95])
plt.subplots_adjust(hspace=0.02, wspace=0.01)
plt.show()

# Print comprehensive metrics summary
print("="*80)
print("COMPREHENSIVE RESULTS SUMMARY")
print("="*80)

for i, sample_info in enumerate(samples):
    sample = sample_info["name"]
    dataset = sample_info["dataset"]
    pred_dir = sample_info["pred_dir"]
    
    # Reload for metrics calculation 
    pred_path = f"{pred_dir}/{sample}_mean.png"
    std_path = f"{pred_dir}/{sample}_std.png"
    GT_path = f"new_data_128/combined/combined/mask/{sample}.png"
    
    gt_mask = plt.imread(GT_path)
    prediction = plt.imread(pred_path)
    std_deviation = plt.imread(std_path)
    
    # Convert to binary for metrics calculation
    gt_binary = (gt_mask > 0.5).astype(int).flatten()
    pred_binary = (prediction > 0.5).astype(int).flatten()
    
    # Calculate metrics
    intersection = np.sum(gt_binary * pred_binary)
    dice_coeff = (2.0 * intersection) / (np.sum(gt_binary) + np.sum(pred_binary)) if (np.sum(gt_binary) + np.sum(pred_binary)) > 0 else 0
    iou = jaccard_score(gt_binary, pred_binary) if len(np.unique(gt_binary)) > 1 or len(np.unique(pred_binary)) > 1 else 0
    
    pred_mask = prediction > 0.5
    mean_uncertainty = np.mean(std_deviation[pred_mask]) if np.any(pred_mask) else 0
    max_uncertainty = np.max(std_deviation)
    coverage = np.mean(pred_binary)
    
    print(f"\n{dataset} Dataset - Sample: {sample}")
    print(f"  DICE Coefficient: {dice_coeff:.4f}")
    print(f"  IoU (Jaccard): {iou:.4f}")
    print(f"  Mean Uncertainty in Predicted Region: {mean_uncertainty:.4f}")
    print(f"  Max Uncertainty: {max_uncertainty:.4f}")
    print(f"  Prediction Coverage: {coverage:.4f}")

print("\n" + "="*80)


# In[ ]:


sample = "CHNCXR_0097_0"
pred_path = f"predictions/predictions_run1Shen/{sample}_mean.png"
std_path = f"predictions/predictions_run1Shen/{sample}_std.png"
input_path = f"predictions/predictions_run1Shen/{sample}_input.png"
GT_path = f"new_data_128/combined/combined/mask/{sample}.png"

sample = "MCUCXR_0294_1"
pred_path = f"predictions/predictions_run1Mont/{sample}_mean.png"
std_path = f"predictions/predictions_run1Mont/{sample}_std.png"
input_path = f"predictions/predictions_run1Mont/{sample}_input.png"
GT_path = f"new_data_128/combined/combined/mask/{sample}.png"


# Load all images
input_img = plt.imread(input_path)
gt_mask = plt.imread(GT_path)
prediction = plt.imread(pred_path)
std_deviation = plt.imread(std_path)

# Create binary thresholded prediction
binary_prediction = (prediction > 0.5).astype(np.float32)

# Create a nice 1x5 subplot figure
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
fig.suptitle(f'DDPM Results for Sample: {sample}', fontsize=16, fontweight='bold')

# Input image
axes[0].imshow(input_img, cmap='gray')
axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
axes[0].axis('off')

# Ground truth mask
axes[1].imshow(gt_mask, cmap='gray')
axes[1].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
axes[1].axis('off')

# DDPM prediction (soft)
axes[2].imshow(prediction, cmap='gray')
axes[2].set_title('DDPM Prediction (Soft)', fontsize=12, fontweight='bold')
axes[2].axis('off')

# DDMP prediction (binary)
axes[3].imshow(binary_prediction, cmap='gray')
axes[3].set_title('DDPM Prediction (Binary)', fontsize=12, fontweight='bold')
axes[3].axis('off')

# Standard deviation
im_std = axes[4].imshow(std_deviation, cmap='viridis')
axes[4].set_title('Prediction Uncertainty (Std)', fontsize=12, fontweight='bold')
axes[4].axis('off')

# Add colorbar for std deviation
cbar = plt.colorbar(im_std, ax=axes[4], shrink=0.8)
cbar.set_label('Standard Deviation', rotation=270, labelpad=20)

# Adjust layout to prevent overlap
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Create an additional overlay comparison
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.suptitle(f'Comparison Overlays for Sample: {sample}', fontsize=16, fontweight='bold')

# Input with ground truth overlay
axes2[0].imshow(input_img, cmap='gray')
axes2[0].imshow(gt_mask, cmap='Reds', alpha=0.3, vmin=0, vmax=1)
axes2[0].set_title('Input + Ground Truth', fontsize=12, fontweight='bold')
axes2[0].axis('off')

# Input with prediction overlay
axes2[1].imshow(input_img, cmap='gray')
axes2[1].imshow(prediction, cmap='Blues', alpha=0.3, vmin=0, vmax=1)
axes2[1].set_title('Input + DDPM Prediction', fontsize=12, fontweight='bold')
axes2[1].axis('off')

# Ground truth vs prediction comparison
# Create a difference map
diff_map = np.abs(gt_mask - prediction)
axes2[2].imshow(input_img, cmap='gray')
axes2[2].imshow(diff_map, cmap='hot', alpha=0.4, vmin=0, vmax=1)
axes2[2].set_title('Prediction Error Map', fontsize=12, fontweight='bold')
axes2[2].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Calculate and display metrics
from sklearn.metrics import jaccard_score

# Convert to binary for metrics calculation
gt_binary = (gt_mask > 0.5).astype(int).flatten()
pred_binary = (prediction > 0.5).astype(int).flatten()

# Calculate DICE coefficient
intersection = np.sum(gt_binary * pred_binary)
dice_coeff = (2.0 * intersection) / (np.sum(gt_binary) + np.sum(pred_binary))

# Calculate IoU
iou = jaccard_score(gt_binary, pred_binary)

# Calculate mean uncertainty in predicted region
pred_mask = prediction > 0.5
mean_uncertainty = np.mean(std_deviation[pred_mask]) if np.any(pred_mask) else 0

print(f"Quantitative Results for {sample}:")
print(f"DICE Coefficient: {dice_coeff:.4f}")
print(f"IoU (Jaccard): {iou:.4f}")
print(f"Mean Uncertainty in Predicted Region: {mean_uncertainty:.4f}")
print(f"Max Uncertainty: {np.max(std_deviation):.4f}")
print(f"Prediction Coverage: {np.mean(pred_binary):.4f} (fraction of image predicted as positive)")


# In[ ]:


sample = "MCUCXR_0294_1"
pred_path = f"predictions/predictions_run1Mont/{sample}_mean.png"
std_path = f"predictions/predictions_run1Mont/{sample}_std.png"
input_path = f"predictions/predictions_run1Mont/{sample}_input.png"
GT_path = f"new_data_128/combined/combined/mask/{sample}.png"

# Load all images
input_img = plt.imread(input_path)
gt_mask = plt.imread(GT_path)
prediction = plt.imread(pred_path)
std_deviation = plt.imread(std_path)

# Create binary thresholded prediction
binary_prediction = (prediction > 0.5).astype(np.float32)

# Create a nice 1x5 subplot figure
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
fig.suptitle(f'DDPM Results for Sample: {sample}', fontsize=16, fontweight='bold')

# Input image
axes[0].imshow(input_img, cmap='gray')
axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
axes[0].axis('off')

# Ground truth mask
axes[1].imshow(gt_mask, cmap='gray')
axes[1].set_title('Ground Truth Mask', fontsize=12, fontweight='bold')
axes[1].axis('off')

# DDPM prediction (soft)
axes[2].imshow(prediction, cmap='gray')
axes[2].set_title('DDPM Prediction (Soft)', fontsize=12, fontweight='bold')
axes[2].axis('off')

# DDMP prediction (binary)
axes[3].imshow(binary_prediction, cmap='gray')
axes[3].set_title('DDPM Prediction (Binary)', fontsize=12, fontweight='bold')
axes[3].axis('off')

# Standard deviation
im_std = axes[4].imshow(std_deviation, cmap='viridis')
axes[4].set_title('Prediction Uncertainty (Std)', fontsize=12, fontweight='bold')
axes[4].axis('off')

# Add colorbar for std deviation
cbar = plt.colorbar(im_std, ax=axes[4], shrink=0.8)
cbar.set_label('Standard Deviation', rotation=270, labelpad=20)

# Adjust layout to prevent overlap
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Create an additional overlay comparison
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.suptitle(f'Comparison Overlays for Sample: {sample}', fontsize=16, fontweight='bold')

# Input with ground truth overlay
axes2[0].imshow(input_img, cmap='gray')
axes2[0].imshow(gt_mask, cmap='Reds', alpha=0.3, vmin=0, vmax=1)
axes2[0].set_title('Input + Ground Truth', fontsize=12, fontweight='bold')
axes2[0].axis('off')

# Input with prediction overlay
axes2[1].imshow(input_img, cmap='gray')
axes2[1].imshow(prediction, cmap='Blues', alpha=0.3, vmin=0, vmax=1)
axes2[1].set_title('Input + DDPM Prediction', fontsize=12, fontweight='bold')
axes2[1].axis('off')

# Ground truth vs prediction comparison
# Create a difference map
diff_map = np.abs(gt_mask - prediction)
axes2[2].imshow(input_img, cmap='gray')
axes2[2].imshow(diff_map, cmap='hot', alpha=0.4, vmin=0, vmax=1)
axes2[2].set_title('Prediction Error Map', fontsize=12, fontweight='bold')
axes2[2].axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Calculate and display metrics
from sklearn.metrics import jaccard_score

# Convert to binary for metrics calculation
gt_binary = (gt_mask > 0.5).astype(int).flatten()
pred_binary = (prediction > 0.5).astype(int).flatten()

# Calculate DICE coefficient
intersection = np.sum(gt_binary * pred_binary)
dice_coeff = (2.0 * intersection) / (np.sum(gt_binary) + np.sum(pred_binary))

# Calculate IoU
iou = jaccard_score(gt_binary, pred_binary)

# Calculate mean uncertainty in predicted region
pred_mask = prediction > 0.5
mean_uncertainty = np.mean(std_deviation[pred_mask]) if np.any(pred_mask) else 0

print(f"Quantitative Results for {sample}:")
print(f"DICE Coefficient: {dice_coeff:.4f}")
print(f"IoU (Jaccard): {iou:.4f}")
print(f"Mean Uncertainty in Predicted Region: {mean_uncertainty:.4f}")
print(f"Max Uncertainty: {np.max(std_deviation):.4f}")
print(f"Prediction Coverage: {np.mean(pred_binary):.4f} (fraction of image predicted as positive)")


# # DICE distribution 

# In[11]:


import pandas as pd


# # Performance historgram

# In[50]:


run = 2
data_Sh = pd.read_csv(f"/home/christian/ATIA/Eval/Run{run}Shen.csv")
data_Darwin = pd.read_csv(f"/home/christian/ATIA/Eval/Run{run}Darwin.csv")
data_mont = pd.read_csv(f"/home/christian/ATIA/Eval/Run{run}Mont.csv")

data_Sh['dataset'] = 'Shen'
data_Darwin['dataset'] = 'Darwin'
data_mont['dataset'] = 'Mont'

data_concatenated = pd.concat([data_Sh, data_Darwin, data_mont])

# Load UNet data
data_Sh_unet = pd.read_csv("/home/christian/ATIA/Eval/UNETShen.csv")
data_Darwin_unet = pd.read_csv("/home/christian/ATIA/Eval/UNETDarwin.csv")
data_mont_unet = pd.read_csv("/home/christian/ATIA/Eval/UNETMont.csv")

data_Sh_unet['dataset'] = 'Shen'
data_Darwin_unet['dataset'] = 'Darwin'
data_mont_unet['dataset'] = 'Mont'

unet_data_concatenated = pd.concat([data_Sh_unet, data_Darwin_unet, data_mont_unet])

# Create combined histograms
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('DDPM vs UNet Performance Distributions', fontsize=16, fontweight='bold')

# Combined Dice Coefficient histogram
axes[0].hist(data_concatenated['dice'], bins=20, alpha=0.6, label='DDPM', color='blue', density=True)
axes[0].hist(unet_data_concatenated['dice'], bins=20, alpha=0.6, label='UNet', color='orange', density=True)
axes[0].set_title('Dice Coefficient Distribution Comparison')
axes[0].set_xlabel('Dice Coefficient')
axes[0].set_ylabel('Density')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Add mean lines
ddpm_mean_dice = data_concatenated['dice'].mean()
unet_mean_dice = unet_data_concatenated['dice'].mean()
axes[0].axvline(ddpm_mean_dice, color='blue', linestyle='--', alpha=0.8, label=f'DDPM Mean: {ddpm_mean_dice:.3f}')
axes[0].axvline(unet_mean_dice, color='orange', linestyle='--', alpha=0.8, label=f'UNet Mean: {unet_mean_dice:.3f}')

# Update legend to include means
axes[0].legend()

# Combined Hausdorff Distance histogram
axes[1].hist(data_concatenated['hausdorff'], bins=20, alpha=0.6, label='DDPM', color='blue', density=True)
axes[1].hist(unet_data_concatenated['hausdorff'], bins=20, alpha=0.6, label='UNet', color='orange', density=True)
axes[1].set_title('Hausdorff Distance Distribution Comparison')
axes[1].set_xlabel('Hausdorff Distance')
axes[1].set_ylabel('Density')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Add mean lines for Hausdorff
ddpm_mean_hd = data_concatenated['hausdorff'].mean()
unet_mean_hd = unet_data_concatenated['hausdorff'].mean()
axes[1].axvline(ddpm_mean_hd, color='blue', linestyle='--', alpha=0.8, label=f'DDPM Mean: {ddpm_mean_hd:.1f}')
axes[1].axvline(unet_mean_hd, color='orange', linestyle='--', alpha=0.8, label=f'UNet Mean: {unet_mean_hd:.1f}')

# Update legend to include means
axes[1].legend()

plt.tight_layout()
plt.show()

# Print summary statistics
print("SUMMARY STATISTICS")
print("="*50)
print("DICE Coefficient:")
print(f"  DDPM: Mean = {ddpm_mean_dice:.4f}, Std = {data_concatenated['dice'].std():.4f}")
print(f"  UNet: Mean = {unet_mean_dice:.4f}, Std = {unet_data_concatenated['dice'].std():.4f}")
print(f"  Difference: {ddpm_mean_dice - unet_mean_dice:.4f} (DDPM - UNet)")

print("\nHausdorff Distance:")
print(f"  DDPM: Mean = {ddpm_mean_hd:.2f}, Std = {data_concatenated['hausdorff'].std():.2f}")
print(f"  UNet: Mean = {unet_mean_hd:.2f}, Std = {unet_data_concatenated['hausdorff'].std():.2f}")
print(f"  Difference: {ddpm_mean_hd - unet_mean_hd:.2f} (DDPM - UNet)")

print(f"\nSample sizes:")
print(f"  DDPM: {len(data_concatenated)} samples")
print(f"  UNet: {len(unet_data_concatenated)} samples")


# In[19]:


# Find the five lowest performing samples based on Dice Coefficient and Hausdorff Distance
lowest_dice = data_concatenated.nsmallest(10, 'dice')

unet_lowest_dice = unet_data_concatenated.nsmallest(10, 'dice')


# In[26]:


# Find the five lowest performing samples based on Dice Coefficient and Hausdorff Distance
lowest_dice = data_concatenated.nsmallest(10, 'dice')

unet_lowest_dice = unet_data_concatenated.nsmallest(10, 'dice')
lowest_dice.merge(unet_lowest_dice, on='file', suffixes=('_ddpm', '_unet'))


# In[24]:


unet_lowest_dice


# In[36]:


# Find the five lowest performing samples based on Dice Coefficient and Hausdorff Distance
ddpm_lowest_dice = data_concatenated.nsmallest(10, 'dice')

unet_lowest_dice = unet_data_concatenated.nsmallest(10, 'dice')
lowest_dice = ddpm_lowest_dice.merge(unet_lowest_dice, on='file', suffixes=('_ddpm', '_unet'))
print("Lowest 5 Dice Coefficient Samples:")
lowest_dice


# In[ ]:


# Display corresponding images
def display_images(sample_ids, datasets, title):
    
    for sample_id, dataset in zip(sample_ids, datasets):
        img_path = os.path.join('/home/christian/ATIA/new_data_128/combined/combined/img', sample_id + ".png")
        mask_path = os.path.join('/home/christian/ATIA/new_data_128/combined/combined/mask', sample_id + ".png")
        pred_path = os.path.join(f'/home/christian/ATIA/predictions/predictions_run2{dataset}', sample_id + "_mean.png")
        Unet_pred_path = os.path.join(f'/home/christian/ATIA/unet_predictions', sample_id + "_prediction.png")

        img = plt.imread(img_path)
        mask = plt.imread(mask_path)
        pred = plt.imread(pred_path)
        binary_pred = (pred > 0.5).astype(np.float32)
        unet_pred = plt.imread(Unet_pred_path)
        unet_binary_pred = (unet_pred > 0.5).astype(np.float32)

        # Display images and also display the score on the title

        plt.figure(figsize=(12, 4))
        plt.axis('off')

        plt.suptitle(f'Sample ID: {sample_id} - {title}', fontsize=16)

        plt.text(0.5, 0.95, f'Dice: {data_concatenated.loc[data_concatenated["file"] == sample_id, "dice_ddpm"].values[0]:.4f}, Hausdorff: {data_concatenated.loc[data_concatenated["file"] == sample_id, "hausdorff_ddpm"].values[0]:.4f}', ha='center', va='center', transform=plt.gca().transAxes)

        plt.subplot(1, 6, 1)
        plt.imshow(img, cmap='gray')
        plt.title('Original Image')
        plt.axis('off')

        plt.subplot(1, 6, 2)
        plt.imshow(mask, cmap='gray')
        plt.title('Ground Truth Mask')
        plt.axis('off')

        plt.subplot(1, 6, 3)
        plt.imshow(pred, cmap='gray')
        plt.title('DDPM Predicted')
        plt.axis('off')

        plt.subplot(1, 6, 4)
        plt.imshow(binary_pred, cmap='gray')
        plt.title('DDPM Binary Predicted')
        plt.axis('off')

        plt.subplot(1, 6, 5)
        plt.imshow(unet_pred, cmap='gray')
        plt.title('UNet Predicted')
        plt.axis('off')

        plt.subplot(1, 6, 6)
        plt.imshow(unet_binary_pred, cmap='gray')
        plt.title('UNet Binary Predicted')
        plt.axis('off')

        plt.show()

display_images(lowest_dice['file'], lowest_dice['dataset_ddpm'].values, 'Lowest Dice Coefficient')
#display_images(highest_hausdorff['file'], 'Highest Hausdorff Distance')


# In[51]:


import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd # Assuming data_concatenated is a pandas DataFrame

# Placeholder for data_concatenated and sample_ids for demonstration
# In your actual code, these would be populated from your analysis
# For demonstration purposes:

lowest_dice = data_concatenated.sort_values(by='dice').head(5)
highest_hausdorff = data_concatenated.sort_values(by='hausdorff', ascending=False).head(5)


def display_images_enhanced(sample_ids_df, title_prefix):
    for index, row in sample_ids_df.iterrows():
        sample_id = row['file']
        dataset = row['dataset'] # Use dataset from the DataFrame row
        dice_score = row['dice']
        hausdorff_score = row['hausdorff']

        # Construct paths (adjust base path as needed)
        base_data_path = '/home/christian/ATIA/new_data_128/combined/combined'
        base_pred_path = '/home/christian/ATIA/predictions/predictions_run2'
        base_unet_pred_path = '/home/christian/ATIA/unet_predictions'

        img_path = os.path.join(base_data_path, 'img', sample_id + ".png")
        mask_path = os.path.join(base_data_path, 'mask', sample_id + ".png")
        pred_path = os.path.join(f'{base_pred_path}{dataset}', sample_id + "_mean.png")
        unet_pred_path = os.path.join(f'{base_unet_pred_path}', sample_id + "_prediction.png")

        # Load images
        img = plt.imread(img_path) if os.path.exists(img_path) else np.zeros((128, 128))
        mask = plt.imread(mask_path) if os.path.exists(mask_path) else np.zeros((128, 128))
        pred = plt.imread(pred_path) if os.path.exists(pred_path) else np.zeros((128, 128))
        unet_pred = plt.imread(unet_pred_path) if os.path.exists(unet_pred_path) else np.zeros((128, 128))

        # Convert predictions to binary
        binary_pred = (pred > 0.5).astype(np.float32)
        unet_binary_pred = (unet_pred > 0.5).astype(np.float32)

        # Create the figure
        fig, axes = plt.subplots(1, 6, figsize=(18, 4)) # Adjusted figsize for more space
        fig.suptitle(f'{title_prefix}: {sample_id} | Dice: {dice_score:.4f}, Hausdorff: {hausdorff_score:.2f}', fontsize=16)

        # Display images
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Ground Truth Mask')
        axes[1].axis('off')

        axes[2].imshow(pred, cmap='gray')
        axes[2].set_title('DDPM Prediction (Soft)')
        axes[2].axis('off')

        axes[3].imshow(binary_pred, cmap='gray')
        axes[3].set_title('DDPM Prediction (Binary)')
        axes[3].axis('off')

        axes[4].imshow(unet_pred, cmap='gray')
        axes[4].set_title('UNet Prediction (Soft)')
        axes[4].axis('off')

        axes[5].imshow(unet_binary_pred, cmap='gray')
        axes[5].set_title('UNet Prediction (Binary)')
        axes[5].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
        plt.show()
        
        # Save images
        save_dir = f'comparison_images/{title_prefix.replace(" ", "_")}'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'{sample_id}_comparison.png')
        fig.savefig(save_path)

# Now call the enhanced function with your actual dataframes
print("Lowest 5 Dice Coefficient Samples:")
print(lowest_dice)
display_images_enhanced(lowest_dice, 'Lowest Dice Coefficient')

print("\nHighest 5 Hausdorff Distance Samples:")
print(highest_hausdorff)
display_images_enhanced(highest_hausdorff, 'Highest Hausdorff Distance')


# In[ ]:


data_concatenated
unet_data_concatenated


# In[47]:


# Model Performance Comparison Analysis
# Merge the two dataframes on filename to align samples
merged_data = pd.merge(data_concatenated, unet_data_concatenated, on='file', suffixes=('_ddpm', '_unet'))

print(f"Total samples for comparison: {len(merged_data)}")
print(f"DDPM mean DICE: {merged_data['dice_ddpm'].mean():.4f} ± {merged_data['dice_ddpm'].std():.4f}")
print(f"UNet mean DICE: {merged_data['dice_unet'].mean():.4f} ± {merged_data['dice_unet'].std():.4f}")
print("="*60)

# 1. FAILURE OVERLAP METRICS
print("1. FAILURE OVERLAP METRICS")
print("-" * 30)

# Define failure threshold
failure_threshold = 0.8
print(f"Failure threshold: DICE < {failure_threshold}")

# Define failure sets
F1_ddpm = set(merged_data[merged_data['dice_ddpm'] < failure_threshold]['file'])
F2_unet = set(merged_data[merged_data['dice_unet'] < failure_threshold]['file'])

print(f"DDPM failures: {len(F1_ddpm)} samples ({len(F1_ddpm)/len(merged_data)*100:.1f}%)")
print(f"UNet failures: {len(F2_unet)} samples ({len(F2_unet)/len(merged_data)*100:.1f}%)")

# Compute overlap metrics
intersection = len(F1_ddpm & F2_unet)
union = len(F1_ddpm | F2_unet)

# Jaccard index (IoU for failures)
jaccard_failures = intersection / union if union > 0 else 0
print(f"Jaccard index for failures: {jaccard_failures:.4f}")

# F1 score for failure detection overlap
f1_failures = (2 * intersection) / (len(F1_ddpm) + len(F2_unet)) if (len(F1_ddpm) + len(F2_unet)) > 0 else 0
print(f"F1 score for failure overlap: {f1_failures:.4f}")

print(f"Common failures: {intersection} samples")
print(f"DDPM-only failures: {len(F1_ddpm) - intersection}")
print(f"UNet-only failures: {len(F2_unet) - intersection}")

print("\n" + "="*60)

# 2. CORRELATION OF PERFORMANCE
print("2. CORRELATION OF PERFORMANCE")
print("-" * 30)

from scipy.stats import pearsonr, spearmanr

# Pearson correlation
pearson_corr, pearson_p = pearsonr(merged_data['dice_ddpm'], merged_data['dice_unet'])
print(f"Pearson correlation: {pearson_corr:.4f} (p-value: {pearson_p:.4e})")

# Spearman correlation
spearman_corr, spearman_p = spearmanr(merged_data['dice_ddpm'], merged_data['dice_unet'])
print(f"Spearman correlation: {spearman_corr:.4f} (p-value: {spearman_p:.4e})")

print("\n" + "="*60)

# 3. PER-SAMPLE DIFFERENCE ANALYSIS
print("3. PER-SAMPLE DIFFERENCE ANALYSIS")
print("-" * 30)

# Calculate differences
merged_data['dice_diff'] = merged_data['dice_ddpm'] - merged_data['dice_unet']

print(f"Mean difference (DDPM - UNet): {merged_data['dice_diff'].mean():.4f}")
print(f"Std of differences: {merged_data['dice_diff'].std():.4f}")
print(f"Max difference (DDPM better): {merged_data['dice_diff'].max():.4f}")
print(f"Min difference (UNet better): {merged_data['dice_diff'].min():.4f}")

# Count samples where each model is better
ddpm_better = len(merged_data[merged_data['dice_diff'] > 0])
unet_better = len(merged_data[merged_data['dice_diff'] < 0])
equal = len(merged_data[merged_data['dice_diff'] == 0])

print(f"DDPM better: {ddpm_better} samples ({ddpm_better/len(merged_data)*100:.1f}%)")
print(f"UNet better: {unet_better} samples ({unet_better/len(merged_data)*100:.1f}%)")
print(f"Equal: {equal} samples ({equal/len(merged_data)*100:.1f}%)")

print("\n" + "="*60)

# 4. RANKING-BASED COMPARISON
print("4. RANKING-BASED COMPARISON")
print("-" * 30)

from scipy.stats import kendalltau

# Compute ranks (higher DICE = better rank)
merged_data['rank_ddpm'] = merged_data['dice_ddpm'].rank(ascending=False)
merged_data['rank_unet'] = merged_data['dice_unet'].rank(ascending=False)

# Kendall's Tau
kendall_tau, kendall_p = kendalltau(merged_data['rank_ddpm'], merged_data['rank_unet'])
print(f"Kendall's Tau (rank correlation): {kendall_tau:.4f} (p-value: {kendall_p:.4e})")

# Spearman on ranks (should be same as Spearman on scores)
rank_spearman, rank_spearman_p = spearmanr(merged_data['rank_ddpm'], merged_data['rank_unet'])
print(f"Spearman on ranks: {rank_spearman:.4f} (p-value: {rank_spearman_p:.4e})")

print("\n" + "="*60)

# 5. AGREEMENT ON RELATIVE PERFORMANCE
print("5. AGREEMENT ON RELATIVE PERFORMANCE")
print("-" * 30)

# Consistency: fraction where DDPM > UNet
consistency = (merged_data['dice_ddpm'] > merged_data['dice_unet']).mean()
print(f"Consistency (DDPM > UNet): {consistency:.4f} ({consistency*100:.1f}%)")

# Alternative: consistency where UNet > DDPM
consistency_unet = (merged_data['dice_unet'] > merged_data['dice_ddpm']).mean()
print(f"Consistency (UNet > DDPM): {consistency_unet:.4f} ({consistency_unet*100:.1f}%)")

# Significant differences (using a small threshold, e.g., 0.05)
diff_threshold = 0.05
significant_ddpm_better = len(merged_data[merged_data['dice_diff'] > diff_threshold])
significant_unet_better = len(merged_data[merged_data['dice_diff'] < -diff_threshold])
similar_performance = len(merged_data[abs(merged_data['dice_diff']) <= diff_threshold])

print(f"\nUsing significance threshold of {diff_threshold}:")
print(f"DDPM significantly better: {significant_ddpm_better} samples ({significant_ddpm_better/len(merged_data)*100:.1f}%)")
print(f"UNet significantly better: {significant_unet_better} samples ({significant_unet_better/len(merged_data)*100:.1f}%)")
print(f"Similar performance: {similar_performance} samples ({similar_performance/len(merged_data)*100:.1f}%)")

print("\n" + "="*60)


# In[48]:


# VISUALIZATION OF MODEL COMPARISON
print("VISUALIZATION OF MODEL COMPARISON")
print("="*60)

# Create a comprehensive comparison plot
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('DDPM vs UNet Performance Comparison', fontsize=16, fontweight='bold')

# 1. Scatter plot: DDPM vs UNet DICE scores
axes[0, 0].scatter(merged_data['dice_ddpm'], merged_data['dice_unet'], alpha=0.6, s=30)
axes[0, 0].plot([0, 1], [0, 1], 'r--', label='Perfect Agreement')
axes[0, 0].set_xlabel('DDPM DICE Score')
axes[0, 0].set_ylabel('UNet DICE Score')
axes[0, 0].set_title('DICE Score Comparison')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Add correlation text
axes[0, 0].text(0.05, 0.95, f'Pearson: {pearson_corr:.3f}\nSpearman: {spearman_corr:.3f}', 
                transform=axes[0, 0].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 2. Histogram of differences
axes[0, 1].hist(merged_data['dice_diff'], bins=30, alpha=0.7, edgecolor='black')
axes[0, 1].axvline(x=0, color='red', linestyle='--', label='No Difference')
axes[0, 1].axvline(x=merged_data['dice_diff'].mean(), color='green', linestyle='-', 
                   label=f'Mean: {merged_data["dice_diff"].mean():.3f}')
axes[0, 1].set_xlabel('DICE Difference (DDPM - UNet)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Distribution of Performance Differences')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Box plots comparing distributions
box_data = [merged_data['dice_ddpm'], merged_data['dice_unet']]
box_plot = axes[0, 2].boxplot(box_data, labels=['DDPM', 'UNet'], patch_artist=True)
box_plot['boxes'][0].set_facecolor('lightblue')
box_plot['boxes'][1].set_facecolor('lightcoral')
axes[0, 2].set_ylabel('DICE Score')
axes[0, 2].set_title('DICE Score Distributions')
axes[0, 2].grid(True, alpha=0.3)

# 4. Rank correlation plot
axes[1, 0].scatter(merged_data['rank_ddpm'], merged_data['rank_unet'], alpha=0.6, s=30)
axes[1, 0].plot([1, len(merged_data)], [1, len(merged_data)], 'r--', label='Perfect Rank Agreement')
axes[1, 0].set_xlabel('DDPM Rank')
axes[1, 0].set_ylabel('UNet Rank')
axes[1, 0].set_title('Rank Comparison')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].text(0.05, 0.95, f'Kendall τ: {kendall_tau:.3f}', 
                transform=axes[1, 0].transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 5. Failure overlap visualization
failure_categories = ['DDPM Only', 'Both Fail', 'UNet Only', 'Both Succeed']
failure_counts = [
    len(F1_ddpm) - intersection,  # DDPM only failures
    intersection,                  # Both fail
    len(F2_unet) - intersection,   # UNet only failures
    len(merged_data) - len(F1_ddpm | F2_unet)  # Both succeed
]

colors = ['lightblue', 'red', 'lightcoral', 'lightgreen']
axes[1, 1].pie(failure_counts, labels=failure_categories, autopct='%1.1f%%', 
               colors=colors, startangle=90)
axes[1, 1].set_title(f'Failure Overlap\n(Threshold: {failure_threshold})')

# 6. Performance advantage heatmap
performance_matrix = np.zeros((3, 3))
labels = ['UNet Much Better\n(>0.1)', 'UNet Better\n(0.05-0.1)', 'Similar\n(±0.05)', 
          'DDPM Better\n(0.05-0.1)', 'DDPM Much Better\n(>0.1)']

# Count samples in each category
much_unet = len(merged_data[merged_data['dice_diff'] < -0.1])
better_unet = len(merged_data[(merged_data['dice_diff'] >= -0.1) & (merged_data['dice_diff'] < -0.05)])
similar = len(merged_data[abs(merged_data['dice_diff']) <= 0.05])
better_ddpm = len(merged_data[(merged_data['dice_diff'] > 0.05) & (merged_data['dice_diff'] <= 0.1)])
much_ddpm = len(merged_data[merged_data['dice_diff'] > 0.1])

categories = [much_unet, better_unet, similar, better_ddpm, much_ddpm]
category_labels = ['UNet >>\\nDDPM', 'UNet >\\nDDPM', 'Similar', 'DDPM >\\nUNet', 'DDPM >>\\nUNet']

bars = axes[1, 2].bar(range(len(categories)), categories, 
                      color=['darkred', 'lightcoral', 'gray', 'lightblue', 'darkblue'])
axes[1, 2].set_xlabel('Performance Category')
axes[1, 2].set_ylabel('Number of Samples')
axes[1, 2].set_title('Performance Advantage Distribution')
axes[1, 2].set_xticks(range(len(categories)))
axes[1, 2].set_xticklabels(category_labels, rotation=45, ha='right')

# Add count labels on bars
for i, bar in enumerate(bars):
    height = bar.get_height()
    axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Additional summary statistics
print(f"\nSUMMARY INSIGHTS:")
print(f"- Models show {'high' if pearson_corr > 0.7 else 'moderate' if pearson_corr > 0.5 else 'low'} correlation (r={pearson_corr:.3f})")
print(f"- {'DDPM' if merged_data['dice_diff'].mean() > 0 else 'UNet'} performs better on average by {abs(merged_data['dice_diff'].mean()):.3f} DICE points")
print(f"- Failure overlap: {intersection}/{len(F1_ddpm | F2_unet)} samples fail in both models ({intersection/len(F1_ddpm | F2_unet)*100:.1f}% of all failures)")
print(f"- Rank agreement: {'Strong' if kendall_tau > 0.7 else 'Moderate' if kendall_tau > 0.5 else 'Weak'} (τ={kendall_tau:.3f})")
print(f"- Most samples ({similar_performance}) show similar performance (within ±{diff_threshold} DICE)")


# In[ ]:


# Problematic original Images

