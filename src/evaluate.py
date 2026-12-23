"""Évaluation finale sur le test set : métriques, matrice de confusion, prédictions.

Exemple : python -m src.evaluate --data-dir data/chest_xray
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score)

from src.dataset import CLASS_NAMES, get_test_loader
from src.model import load_model


def collect_predictions(model, loader, device):
    """Retourne (vraies classes, probabilités de PNEUMONIA)."""
    targets, probs = [], []
    with torch.no_grad():
        for data, target in loader:
            probs.append(model(data.to(device)).exp()[:, 1].cpu())
            targets.append(target)
    return torch.cat(targets), torch.cat(probs)


def plot_predictions(dataset, targets, preds, path, n=10):
    """Affiche n images réparties sur tout le test set (vert = correct, rouge = erreur)."""
    n = min(n, len(dataset))
    indices = torch.linspace(0, len(dataset) - 1, n).long().tolist()
    fig = plt.figure(figsize=(14, 6))
    for i, idx in enumerate(indices):
        ax = fig.add_subplot(2, (n + 1) // 2, i + 1)
        ax.imshow(dataset[idx][0][0], cmap='gray')
        color = 'green' if preds[idx] == targets[idx] else 'red'
        ax.set_title('Pred: {}\nGT: {}'.format(
            CLASS_NAMES[preds[idx]], CLASS_NAMES[targets[idx]]), fontsize=8, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Évaluation du CNN chest_xray')
    parser.add_argument('--data-dir', default='data/chest_xray')
    parser.add_argument('--model-path', default='models/best_model.pth')
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = get_test_loader(args.data_dir, args.batch_size, args.num_workers)
    model = load_model(args.model_path, device)
    targets, probs = collect_predictions(model, loader, device)
    preds = (probs > 0.5).long()

    options = dict(labels=[0, 1], target_names=CLASS_NAMES, zero_division=0)
    print(classification_report(targets, preds, digits=3, **options))
    metrics = classification_report(targets, preds, output_dict=True, **options)
    metrics['accuracy'] = (preds == targets).float().mean().item()
    metrics['roc_auc'] = float(roc_auc_score(targets, probs))
    print('Accuracy : {:.1f}% — ROC AUC : {:.3f}'.format(
        100 * metrics['accuracy'], metrics['roc_auc']))

    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    matrix = confusion_matrix(targets, preds, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(cmap='Blues')
    display.figure_.savefig(os.path.join(args.results_dir, 'matrice_confusion.png'), dpi=120)
    plt.close(display.figure_)

    plot_predictions(loader.dataset, targets, preds,
                     os.path.join(args.results_dir, 'predictions.png'))
    print('Résultats enregistrés dans', args.results_dir)


if __name__ == '__main__':
    main()
