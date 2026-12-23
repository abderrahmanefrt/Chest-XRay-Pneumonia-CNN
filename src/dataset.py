"""Chargement du dataset chest_xray (NORMAL vs PNEUMONIA)."""
import os

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import ConcatDataset, DataLoader, random_split

CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class TransformDataset(torch.utils.data.Dataset):
    """Applique un transform différent à chaque sous-ensemble (train / val)."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return self.transform(img), label


def _image_folder(data_dir, split, transform=None):
    path = os.path.join(data_dir, split)
    if not os.path.isdir(path):
        raise SystemExit(f'Dossier introuvable : {path} (voir la section Dataset du README)')
    dataset = torchvision.datasets.ImageFolder(root=path, transform=transform)
    if dataset.classes != CLASS_NAMES:
        raise SystemExit(f'Classes attendues {CLASS_NAMES}, trouvées {dataset.classes} dans {path}')
    return dataset


def get_train_val_loaders(data_dir, batch_size=32, num_workers=2):
    """Fusionne train + val (val = 16 images seulement) puis recoupe en 85 % / 15 %.

    Retourne (train_loader, val_loader, class_counts), class_counts étant le
    nombre d'images d'entraînement de chaque classe.
    """
    folders = [_image_folder(data_dir, 'train'), _image_folder(data_dir, 'val')]
    full_train = ConcatDataset(folders)
    val_size = int(0.15 * len(full_train))
    train_split, val_split = random_split(
        full_train, [len(full_train) - val_size, val_size],
        generator=torch.Generator().manual_seed(42))

    targets = torch.tensor(folders[0].targets + folders[1].targets)
    class_counts = torch.bincount(targets[train_split.indices], minlength=len(CLASS_NAMES))

    train_loader = DataLoader(TransformDataset(train_split, train_transform),
                              batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(TransformDataset(val_split, val_test_transform),
                            batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, class_counts


def get_test_loader(data_dir, batch_size=32, num_workers=2):
    return DataLoader(_image_folder(data_dir, 'test', val_test_transform),
                      batch_size=batch_size, shuffle=False, num_workers=num_workers)
