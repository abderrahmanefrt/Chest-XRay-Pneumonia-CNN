"""Prédiction sur une ou plusieurs radiographies.

Exemple : python -m src.predict chemin/vers/radio.jpeg
"""
import argparse

import torch
from PIL import Image

from src.dataset import CLASS_NAMES, val_test_transform
from src.model import load_model


def predict(model, image_path, device):
    """Retourne (classe prédite, probabilité de cette classe)."""
    # Conversion en RGB comme le fait ImageFolder pendant l'entraînement
    with Image.open(image_path) as img:
        x = val_test_transform(img.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = model(x).exp()[0]
    idx = probs.argmax().item()
    return CLASS_NAMES[idx], probs[idx].item()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prédiction NORMAL / PNEUMONIA')
    parser.add_argument('images', nargs='+')
    parser.add_argument('--model-path', default='models/best_model.pth')
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model_path, device)
    for path in args.images:
        label, prob = predict(model, path, device)
        print(f'{path} : {label} ({100 * prob:.1f}%)')


if __name__ == '__main__':
    main()
