"""Réseau CNN from scratch (même architecture que notebooks/03_chest_xray_cnn.ipynb)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """3 blocs convolutifs + 3 couches fully connected, sortie LogSoftmax (2 classes)."""

    def __init__(self):
        super().__init__()

        # Convolutions valides (sans padding), chacune suivie d'une BatchNorm
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3)
        self.conv3_drop = nn.Dropout2d(p=0.25)
        self.bn3 = nn.BatchNorm2d(128)

        # Taille du vecteur aplati, calculée par un forward « fantôme »
        self._flat_size = self._get_flat_size()

        self.fc1 = nn.Linear(self._flat_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p=0.5)

    def _features(self, x):
        """Partie convolutive : Conv -> (Dropout2D) -> BatchNorm -> MaxPool -> ReLU."""
        x = F.relu(F.max_pool2d(self.bn1(self.conv1(x)), 2))
        x = F.relu(F.max_pool2d(self.bn2(self.conv2_drop(self.conv2(x))), 2))
        x = F.relu(F.max_pool2d(self.bn3(self.conv3_drop(self.conv3(x))), 2))
        return x

    def _get_flat_size(self):
        with torch.no_grad():
            return self._features(torch.zeros(1, 1, 224, 224)).view(1, -1).shape[1]

    def forward(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return F.log_softmax(self.fc3(x), dim=1)


def weights_init(layer_in):
    """Initialisation He, adaptée aux activations ReLU."""
    if isinstance(layer_in, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_uniform_(layer_in.weight)
        if layer_in.bias is not None:
            layer_in.bias.data.fill_(0.0)


def load_model(path, device):
    """Recharge un modèle sauvegardé (state_dict) en mode évaluation."""
    model = Net()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
