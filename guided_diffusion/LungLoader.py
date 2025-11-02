from torch.utils.data import Dataset  
import os
import torch
from PIL import Image
from torchvision import transforms
from torchvision.io import  read_image

class MyImageDataset(Dataset):
    def __init__(self, path, data_split = "train", is_text_file=False, augmentation=False, test=False):
        """
        Simple image dataset loader.

        Args:
            data_dir: Directory containing images
            image_size: Size to resize images to
            file_list_path: Optional path to text file containing image filenames
            augmentation: Boolean to enable data augmentation
            test: Boolean to load test set and track filenames
        """
        self.data_dir = path
        self.image_paths = []
        self.mask_paths = []
        self.augmentation = augmentation
        self.test = test
        self.filenames = []  # Store filenames for test mode

        # Define augmentation transforms for lung X-rays
        if self.augmentation:
            # Geometric transforms (applied to both image and mask)
            self.geometric_transform = transforms.Compose([
                transforms.RandomRotation(degrees=10),  # Random rotation ±10 degrees
                transforms.RandomHorizontalFlip(p=0.5),  # 50% chance horizontal flip
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # Small translation
            ])
            # Color transforms (applied only to image, not mask)
            self.color_transform = transforms.ColorJitter(brightness=0.1, contrast=0.1)
        else:
            self.geometric_transform = None
            self.color_transform = None

        if is_text_file:
            with open(path + f"/{data_split}.txt", 'r') as f:
                lines = f.readlines()
                for line in lines:
                    file_name = line.strip().split()[0]
                    self.image_paths.append(os.path.join(path + "/img/", file_name))
                    self.mask_paths.append(os.path.join(path + "/mask/", file_name))
                    if self.test:
                        self.filenames.append(file_name)
            return
        else:
            for img in os.listdir(path + "/img/"):
                img_path = os.path.join(path + "/img/", img)
                self.image_paths.append(img_path)
                if self.test:
                    self.filenames.append(img)

            for mask in os.listdir(path + "/mask/"):
                mask_path = os.path.join(path + "/mask/", mask)
                self.mask_paths.append(mask_path)
        


    def __len__(self):
        return len(self.image_paths)

    def get_filename(self, idx):
        """Get the filename for a given index (useful in test mode)."""
        if self.test and idx < len(self.filenames):
            return self.filenames[idx]
        else:
            # Fallback to extracting from path
            return os.path.basename(self.image_paths[idx])

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        try:
            # Load image
            image = read_image(image_path)
            mask = read_image(mask_path)

            # Apply augmentation if enabled
            if self.augmentation and self.geometric_transform is not None:
                # Convert to PIL for transforms, then back to tensor
                image_pil = transforms.ToPILImage()(image)
                mask_pil = transforms.ToPILImage()(mask)

                # Apply same random seed for geometric transforms (both image and mask)
                seed = torch.randint(0, 2**32, (1,)).item()
                torch.manual_seed(seed)
                image_pil = self.geometric_transform(image_pil)
                torch.manual_seed(seed)
                mask_pil = self.geometric_transform(mask_pil)

                image_pil = self.color_transform(image_pil)

                # Convert back to tensor
                image = transforms.ToTensor()(image_pil)
                mask = transforms.ToTensor()(mask_pil)
            else:
                # Normalize to [0, 1] range
                image = image / 255.0
                mask = mask / 255.0

            # Ensure float32 dtype
            image = image.to(torch.float32)
            mask = mask.to(torch.float32)

            return image, mask

        except Exception as e:
            print(f"Error loading image {image_path} or mask {mask_path}: {e}")
            # Return a default value or raise an exception
            return None, None
