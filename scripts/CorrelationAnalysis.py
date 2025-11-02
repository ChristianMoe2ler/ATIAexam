#!/usr/bin/env python
# coding: utf-8

# # Data preprocess

# In[2]:


import torch.distributed as dist


# In[3]:


import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import cv2
import torch as th
from torchvision.io import read_image


# In[4]:


from guided_diffusion.LungLoader import MyImageDataset
from torch.utils.data import DataLoader


# In[5]:


run = 1
data_Sh = pd.read_csv(f"Eval/Run{run}Shen.csv")
data_Darwin = pd.read_csv(f"Eval/Run{run}Darwin.csv")
data_mont = pd.read_csv(f"Eval/Run{run}Mont.csv")


# In[6]:


data_Sh.head()


# In[7]:


import numpy as np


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

def calculate_entropy_from_file(file_path, eps=1e-8, run=1):
    """
    Calculate entropy for a grayscale prediction mask loaded from a file.
    
    Args:
        file_path: Path to the image file
        eps: Small epsilon to avoid log(0)
    """
    if file_path.startswith("MCUCXR"):
        total_file_path = f"predictions/predictions_run{run}Mont/"
    elif file_path.startswith("CHNCXR"):
        total_file_path = f"predictions/predictions_run{run}Shen/"
    else:
        total_file_path = f"predictions/predictions_run{run}Darwin/"

    total_file_path = total_file_path + file_path + "_mean.png"
    # Load the image
    image = cv2.imread(total_file_path, cv2.IMREAD_GRAYSCALE) / 255.0
    return calculate_entropy(image, eps=eps)

def safe_logit(x, eps=1e-6):
    """Apply logit transform safely, avoiding inf at 0 or 1."""
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


# In[31]:


run = 1
data_Sh = pd.read_csv(f"Eval/Run{run}Shen.csv")
data_Darwin = pd.read_csv(f"Eval/Run{run}Darwin.csv")
data_mont = pd.read_csv(f"Eval/Run{run}Mont.csv")

data_Sh['entropy'] = data_Sh.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)
data_Darwin['entropy'] = data_Darwin.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)
data_mont['entropy'] = data_mont.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)

# Enhanced Entropy-logdice Correlation Analysis with Statistical Insights
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import numpy as np

# Set up the enhanced visualization
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(20, 12))

# Create a 2x3 grid layout
gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.3, wspace=0.25)

# Define dataset information
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Store correlation results for summary
correlation_results = []

# Top row: Enhanced scatter plots with regression lines
for i, dataset_info in enumerate(datasets):
    ax = fig.add_subplot(gs[0, i])
    data = dataset_info['data']
    # Calculate correlations
    pearson_r, pearson_p = pearsonr(data['entropy'], data['logdice'])
    spearman_r, spearman_p = spearmanr(data['entropy'], data['logdice'])
    
    # Store results
    correlation_results.append({
        'dataset': dataset_info['name'],
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'n_samples': len(data)
    })
    
    # Create enhanced scatter plot
    scatter = ax.scatter(data['entropy'], data['logdice'], 
                        c=dataset_info['color'], 
                        marker=dataset_info['marker'],
                        s=60, alpha=0.7, edgecolors='white', linewidth=0.5)
    
    # Add regression line with confidence interval
    x_smooth = np.linspace(data['entropy'].min(), data['entropy'].max(), 100)
    slope, intercept = np.polyfit(data['entropy'], data['logdice'], 1)
    y_smooth = slope * x_smooth + intercept
    
    ax.plot(x_smooth, y_smooth, color=dataset_info['color'], linewidth=2, alpha=0.8)
    
    # Calculate prediction intervals
    residuals = data['logdice'] - (slope * data['entropy'] + intercept)
    mse = np.mean(residuals**2)
    std_error = np.sqrt(mse)
    
    ax.fill_between(x_smooth, y_smooth - 1.96*std_error, y_smooth + 1.96*std_error, 
                   color=dataset_info['color'], alpha=0.2)
    
    # Formatting
    ax.set_xlabel('Entropy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Logit(DICE)', fontsize=12, fontweight='bold')
    ax.set_title(f'{dataset_info["name"]} Dataset\nPearson r = {pearson_r:.3f} (p = {pearson_p:.3e})\n'
                f'Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.3e})', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Add sample size
    ax.text(0.05, 0.95, f'n = {len(data)}', transform=ax.transAxes, 
           bbox=dict(boxstyle="round,pad=0.3", facecolor=dataset_info['color'], alpha=0.3),
           fontsize=11, fontweight='bold')
    
    # Grid and styling
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Main title
fig.suptitle('Entropy-dice Correlation Analysis DDPM', 
             fontsize=18, fontweight='bold', y=0.98)

plt.tight_layout()
plt.show()



# In[32]:


import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import numpy as np


run = 1
data_Sh = pd.read_csv(f"Eval/Run{run}Shen.csv")
data_Darwin = pd.read_csv(f"Eval/Run{run}Darwin.csv")
data_mont = pd.read_csv(f"Eval/Run{run}Mont.csv")

data_Sh['entropy'] = data_Sh.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)
data_Darwin['entropy'] = data_Darwin.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)
data_mont['entropy'] = data_mont.apply(lambda x: calculate_entropy_from_file(x['file'], run=run), axis=1)

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)
# Example: assuming data_Sh, data_Darwin, and data_mont are pandas DataFrames
# each with columns ['entropy', 'dice']

def safe_logit(x, eps=1e-6):
    """Apply logit transform safely, avoiding inf at 0 or 1."""
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))

plt.style.use('seaborn-v0_8')
fig, ax = plt.subplots(figsize=(10, 7))

# Dataset info
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Combine data
all_entropy, all_dice_logit = [], []

for d in datasets:
    dice_logit = safe_logit(d['data']['dice'])
    ax.scatter(
        d['data']['entropy'], dice_logit,
        c=d['color'], marker=d['marker'], s=60, alpha=0.7, edgecolors='white',
        label=f"{d['name']} (n={len(d['data'])})"
    )
    all_entropy.extend(d['data']['entropy'])
    all_dice_logit.extend(dice_logit)

# Compute overall pearson correlation (on original values)
all_dice_orig = np.concatenate([d['data']['dice'] for d in datasets])
rho, pval = pearsonr(all_entropy, all_dice_orig)

# Fit regression line for visualization (on logit-transformed DICE)
slope, intercept = np.polyfit(all_entropy, all_dice_logit, 1)
x_vals = np.linspace(min(all_entropy), max(all_entropy), 100)
y_vals = slope * x_vals + intercept
ax.plot(x_vals, y_vals, 'k--', lw=2, alpha=0.8, label=f'Trend (ρ={rho:.3f}, p={pval:.2e})')

# Formatting
ax.set_xlabel('Entropy', fontsize=13, fontweight='bold')
ax.set_ylabel('Logit(DICE)', fontsize=13, fontweight='bold')
ax.set_title(f'Entropy Dice Correlation DDPM (Pearson ρ = {rho:.3f}, p = {pval:.2e})',
             fontsize=15, fontweight='bold', pad=15)
ax.legend(frameon=True, fancybox=True, shadow=True)
ax.grid(True, alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()


# ## U-Net

# In[33]:


# Enhanced Entropy-logdice Correlation Analysis with Statistical Insights
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import numpy as np


data_Sh = pd.read_csv("Eval/UNETShen.csv")
data_Darwin = pd.read_csv("Eval/UNETDarwin.csv")
data_mont = pd.read_csv("Eval/UNETMont.csv")

data_Sh = data_Sh.dropna()
data_Darwin = data_Darwin.dropna()
data_mont = data_mont.dropna()

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)


# Set up the enhanced visualization
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(20, 12))

# Create a 2x3 grid layout
gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.3, wspace=0.25)

# Define dataset information
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Store correlation results for summary
correlation_results = []

# Top row: Enhanced scatter plots with regression lines
for i, dataset_info in enumerate(datasets):
    ax = fig.add_subplot(gs[0, i])
    data = dataset_info['data']
    # Calculate correlations
    pearson_r, pearson_p = pearsonr(data['entropy'], data['logdice'])
    spearman_r, spearman_p = spearmanr(data['entropy'], data['logdice'])
    
    # Store results
    correlation_results.append({
        'dataset': dataset_info['name'],
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'n_samples': len(data)
    })
    
    # Create enhanced scatter plot
    scatter = ax.scatter(data['entropy'], data['logdice'], 
                        c=dataset_info['color'], 
                        marker=dataset_info['marker'],
                        s=60, alpha=0.7, edgecolors='white', linewidth=0.5)
    
    # Add regression line with confidence interval
    x_smooth = np.linspace(data['entropy'].min(), data['entropy'].max(), 100)
    slope, intercept = np.polyfit(data['entropy'], data['logdice'], 1)
    y_smooth = slope * x_smooth + intercept
    
    ax.plot(x_smooth, y_smooth, color=dataset_info['color'], linewidth=2, alpha=0.8)
    
    # Calculate prediction intervals
    residuals = data['logdice'] - (slope * data['entropy'] + intercept)
    mse = np.mean(residuals**2)
    std_error = np.sqrt(mse)
    
    ax.fill_between(x_smooth, y_smooth - 1.96*std_error, y_smooth + 1.96*std_error, 
                   color=dataset_info['color'], alpha=0.2)
    
    # Formatting
    ax.set_xlabel('Entropy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Logit(DICE)', fontsize=12, fontweight='bold')
    ax.set_title(f'{dataset_info["name"]} Dataset\nPearson r = {pearson_r:.3f} (p = {pearson_p:.3e})\n'
                f'Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.3e})', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Add sample size
    ax.text(0.05, 0.95, f'n = {len(data)}', transform=ax.transAxes, 
           bbox=dict(boxstyle="round,pad=0.3", facecolor=dataset_info['color'], alpha=0.3),
           fontsize=11, fontweight='bold')
    
    # Grid and styling
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Main title
fig.suptitle('Entropy-dice Correlation Analysis U-Net', 
             fontsize=18, fontweight='bold', y=0.98)

plt.tight_layout()
plt.show()



# In[34]:


import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import numpy as np

# Example: assuming data_Sh, data_Darwin, and data_mont are pandas DataFrames
# each with columns ['entropy', 'dice']

def safe_logit(x, eps=1e-6):
    """Apply logit transform safely, avoiding inf at 0 or 1."""
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


data_Sh = pd.read_csv("Eval/UNETShen.csv")
data_Darwin = pd.read_csv("Eval/UNETDarwin.csv")
data_mont = pd.read_csv("Eval/UNETMont.csv")

data_Sh = data_Sh.dropna()
data_Darwin = data_Darwin.dropna()
data_mont = data_mont.dropna()

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)

plt.style.use('seaborn-v0_8')
fig, ax = plt.subplots(figsize=(10, 7))

# Dataset info
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Combine data
all_entropy, all_dice_logit = [], []

for d in datasets:
    dice_logit = safe_logit(d['data']['dice'])
    ax.scatter(
        d['data']['entropy'], dice_logit,
        c=d['color'], marker=d['marker'], s=60, alpha=0.7, edgecolors='white',
        label=f"{d['name']} (n={len(d['data'])})"
    )
    all_entropy.extend(d['data']['entropy'])
    all_dice_logit.extend(dice_logit)

# Compute overall pearson correlation (on original values)
all_dice_orig = np.concatenate([d['data']['dice'] for d in datasets])
rho, pval = pearsonr(all_entropy, all_dice_orig)

# Fit regression line for visualization (on logit-transformed DICE)
slope, intercept = np.polyfit(all_entropy, all_dice_logit, 1)
x_vals = np.linspace(min(all_entropy), max(all_entropy), 100)
y_vals = slope * x_vals + intercept
ax.plot(x_vals, y_vals, 'k--', lw=2, alpha=0.8, label=f'Trend (ρ={rho:.3f}, p={pval:.2e})')

# Formatting
ax.set_xlabel('Entropy', fontsize=13, fontweight='bold')
ax.set_ylabel('Logit(DICE)', fontsize=13, fontweight='bold')
ax.set_title(f'Entropy Dice Correlation U-Net (Pearson ρ = {rho:.3f}, p = {pval:.2e})',
             fontsize=15, fontweight='bold', pad=15)
ax.legend(frameon=True, fancybox=True, shadow=True)
ax.grid(True, alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()


# In[ ]:





# # UNet DICE

# In[25]:


import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import cv2

from torchvision.io import read_image


# In[35]:


data_Sh = pd.read_csv("Eval/shenDICE.csv")
data_Darwin = pd.read_csv("Eval/darwinDICE.csv")
data_mont = pd.read_csv("Eval/montDICE.csv")

data_Sh = data_Sh.dropna()
data_Darwin = data_Darwin.dropna()
data_mont = data_mont.dropna()

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)


# Enhanced Entropy-logdice Correlation Analysis with Statistical Insights
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import numpy as np

# Set up the enhanced visualization
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(20, 12))

# Create a 2x3 grid layout
gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.3, wspace=0.25)

# Define dataset information
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Store correlation results for summary
correlation_results = []

# Top row: Enhanced scatter plots with regression lines
for i, dataset_info in enumerate(datasets):
    ax = fig.add_subplot(gs[0, i])
    data = dataset_info['data']
    # Calculate correlations
    pearson_r, pearson_p = pearsonr(data['entropy'], data['logdice'])
    spearman_r, spearman_p = spearmanr(data['entropy'], data['logdice'])
    
    # Store results
    correlation_results.append({
        'dataset': dataset_info['name'],
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'n_samples': len(data)
    })
    
    # Create enhanced scatter plot
    scatter = ax.scatter(data['entropy'], data['logdice'], 
                        c=dataset_info['color'], 
                        marker=dataset_info['marker'],
                        s=60, alpha=0.7, edgecolors='white', linewidth=0.5)
    
    # Add regression line with confidence interval
    x_smooth = np.linspace(data['entropy'].min(), data['entropy'].max(), 100)
    slope, intercept = np.polyfit(data['entropy'], data['logdice'], 1)
    y_smooth = slope * x_smooth + intercept
    
    ax.plot(x_smooth, y_smooth, color=dataset_info['color'], linewidth=2, alpha=0.8)
    
    # Calculate prediction intervals
    residuals = data['logdice'] - (slope * data['entropy'] + intercept)
    mse = np.mean(residuals**2)
    std_error = np.sqrt(mse)
    
    ax.fill_between(x_smooth, y_smooth - 1.96*std_error, y_smooth + 1.96*std_error, 
                   color=dataset_info['color'], alpha=0.2)
    
    # Formatting
    ax.set_xlabel('Entropy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Logit(DICE)', fontsize=12, fontweight='bold')
    ax.set_title(f'{dataset_info["name"]} Dataset\nPearson r = {pearson_r:.3f} (p = {pearson_p:.3e})\n'
                f'Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.3e})', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Add sample size
    ax.text(0.05, 0.95, f'n = {len(data)}', transform=ax.transAxes, 
           bbox=dict(boxstyle="round,pad=0.3", facecolor=dataset_info['color'], alpha=0.3),
           fontsize=11, fontweight='bold')
    
    # Grid and styling
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Main title
fig.suptitle('Entropy-dice Correlation Analysis DDPM', 
             fontsize=18, fontweight='bold', y=0.98)

plt.tight_layout()
plt.show()



# In[36]:


import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import numpy as np


data_Sh = pd.read_csv("Eval/shenDICE.csv")
data_Darwin = pd.read_csv("Eval/darwinDICE.csv")
data_mont = pd.read_csv("Eval/montDICE.csv")

data_Sh = data_Sh.dropna()
data_Darwin = data_Darwin.dropna()
data_mont = data_mont.dropna()

data_Sh['logdice'] = data_Sh['dice'].apply(safe_logit)
data_Darwin['logdice'] = data_Darwin['dice'].apply(safe_logit)
data_mont['logdice'] = data_mont['dice'].apply(safe_logit)

# Example: assuming data_Sh, data_Darwin, and data_mont are pandas DataFrames
# each with columns ['entropy', 'dice']

def safe_logit(x, eps=1e-6):
    """Apply logit transform safely, avoiding inf at 0 or 1."""
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))

plt.style.use('seaborn-v0_8')
fig, ax = plt.subplots(figsize=(10, 7))

# Dataset info
datasets = [
    {'data': data_Sh, 'name': 'Shenzhen', 'color': '#2E86AB', 'marker': 'o'},
    {'data': data_Darwin, 'name': 'Darwin', 'color': '#A23B72', 'marker': 's'},
    {'data': data_mont, 'name': 'Montgomery', 'color': '#F18F01', 'marker': '^'}
]

# Combine data
all_entropy, all_dice_logit = [], []

for d in datasets:
    dice_logit = safe_logit(d['data']['dice'])
    ax.scatter(
        d['data']['entropy'], dice_logit,
        c=d['color'], marker=d['marker'], s=60, alpha=0.7, edgecolors='white',
        label=f"{d['name']} (n={len(d['data'])})"
    )
    all_entropy.extend(d['data']['entropy'])
    all_dice_logit.extend(dice_logit)

# Compute overall pearson correlation (on original values)
all_dice_orig = np.concatenate([d['data']['dice'] for d in datasets])
rho, pval = pearsonr(all_entropy, all_dice_orig)

# Fit regression line for visualization (on logit-transformed DICE)
slope, intercept = np.polyfit(all_entropy, all_dice_logit, 1)
x_vals = np.linspace(min(all_entropy), max(all_entropy), 100)
y_vals = slope * x_vals + intercept
ax.plot(x_vals, y_vals, 'k--', lw=2, alpha=0.8, label=f'Trend (ρ={rho:.3f}, p={pval:.2e})')

# Formatting
ax.set_xlabel('Entropy', fontsize=13, fontweight='bold')
ax.set_ylabel('Logit(DICE)', fontsize=13, fontweight='bold')
ax.set_title(f'Entropy Dice Correlation DDPM (Pearson ρ = {rho:.3f}, p = {pval:.2e})',
             fontsize=15, fontweight='bold', pad=15)
ax.legend(frameon=True, fancybox=True, shadow=True)
ax.grid(True, alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:





# 
