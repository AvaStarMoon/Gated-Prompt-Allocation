import numpy as np
from pathlib import Path
from typing import Tuple
from PIL import Image

from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchvision.transforms.functional import InterpolationMode


class SequentialNCT:
    """Sequential NCT-CRC-HE-100K Dataset configuration class.
    Contains transforms and normalization constants for NCT dataset.
    Similar to seq_nct-224-allimage.py's SequentialNCT class.
    """
    
    N_CLASSES = 9
    N_TASKS = 3  # 9 classes, 3 tasks, 3 classes per task
    N_CLASSES_PER_TASK = 3
    SIZE = (224, 224)
    #NCT
    MEAN = [0.7407602678765357, 0.5331834983258512, 0.7059645662899071]
    STD = [0.1645373747807355, 0.21727045770713097, 0.15716628264487972]
    #NCT  mean: [0.7407972719812607, 0.5332654689610944, 0.7060039091927653]
    #NCT  std : [0.16458078549013125, 0.21741821531207062, 0.15727366133689027]
    #CRC 训练集 mean: [0.7269596123113865, 0.5353846986752981, 0.7093665061342523]
    #CRC 训练集 std : [0.1816720444314934, 0.24246543915041732, 0.17711712459546333]
    #MEAN = [0.7269596123113865, 0.5353846986752981, 0.7093665061342523]
    #STD = [0.1816720444314934, 0.24246543915041732, 0.17711712459546333]
    
    @staticmethod
    def get_train_transform(input_size=224):
        """Get training transform pipeline for NCT dataset."""
        return transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(input_size),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=SequentialNCT.MEAN, std=SequentialNCT.STD),
        ])
    
    @staticmethod
    def get_test_transform(input_size=224):
        """Get test/validation transform pipeline for NCT dataset."""
        return transforms.Compose([
            transforms.Resize(size=(256, 256), interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=SequentialNCT.MEAN, std=SequentialNCT.STD),
        ])
    
    @staticmethod
    def get_transform(is_train=True, input_size=224):
        """Get transform based on training or testing mode."""
        if is_train:
            return SequentialNCT.get_train_transform(input_size)
        else:
            return SequentialNCT.get_test_transform(input_size)
    
    @staticmethod
    def get_normalization_transform():
        """Get normalization transform only."""
        return transforms.Normalize(mean=SequentialNCT.MEAN, std=SequentialNCT.STD)


class MyNCT(Dataset):
    N_CLASSES = 9
    LABELS = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        split = 'train' if train else 'test'
        split_dir = Path(root) / split

        self.data = []
        self.targets = []#list of class indices for each image

        class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])#sorted list of directories in the split directory to ensure consistent ordering.

        for class_dir in class_dirs:
            class_idx = int(class_dir.name.split('_')[0])#extract class index from folder name (e.g., "0_ADI" -> 0)
            image_files = sorted([f for f in class_dir.iterdir() if f.suffix.lower() == '.tif'])#extract all .tif files in this class directory
            
            for img_file in image_files:
                self.data.append(str(img_file))#add the image file path to the data list
                self.targets.append(class_idx)#add the class index to the targets lists

        self.data = np.array(self.data)
        self.targets = np.array(self.targets)
        
        # Create classes attribute for compatibility with DualPrompt
        self.classes = self.LABELS

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index: int) -> Tuple[Image.Image, int]:
        img_path, target = self.data[index], self.targets[index]

        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target
