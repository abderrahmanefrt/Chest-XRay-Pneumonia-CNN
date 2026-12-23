"""Entraînement du CNN.

Exemple : python -m src.train --data-dir data/chest_xray --epochs 10
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.dataset import get_train_val_loaders
from src.model import Net, weights_init


def train(model, loader, optimizer, device, epoch, class_weights=None):
    """Une epoch d'entraînement. Retourne la loss moyenne."""
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target, weight=class_weights)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(data)
        if batch_idx % 20 == 0:
            print('Train Epoch: {} [{}/{}]\tLoss: {:.6f}'.format(
                epoch, batch_idx * loader.batch_size, len(loader.dataset), loss.item()))
    return total_loss / len(loader.dataset)


def validate(model, loader, device):
    """Retourne (loss moyenne, accuracy en %)."""
    model.eval()
    val_loss, correct = 0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += F.nll_loss(output, target, reduction='sum').item()
            correct += (output.argmax(dim=1) == target).sum().item()
    n = len(loader.dataset)
    print('\nValidation — Avg. loss: {:.4f}, Accuracy: {}/{} ({:.1f}%)\n'.format(
        val_loss / n, correct, n, 100. * correct / n))
    return val_loss / n, 100. * correct / n


def plot_history(history, path):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history['train_loss'], marker='o', label='Train')
    ax1.plot(epochs, history['val_loss'], marker='o', label='Validation')
    ax1.set(title='Loss', xlabel='Epoch')
    ax1.legend()
    ax2.plot(epochs, history['val_acc'], marker='o')
    ax2.set(title='Accuracy de validation (%)', xlabel='Epoch')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Entraînement du CNN chest_xray')
    parser.add_argument('--data-dir', default='data/chest_xray')
    parser.add_argument('--model-path', default='models/best_model.pth')
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--class-weights', action='store_true',
                        help='pondère la loss pour compenser le déséquilibre des classes')
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device :', device)

    train_loader, val_loader, counts = get_train_val_loaders(
        args.data_dir, args.batch_size, args.num_workers)
    print('Train :', len(train_loader.dataset), '— Val :', len(val_loader.dataset))

    class_weights = None
    if args.class_weights:
        if (counts == 0).any():
            raise SystemExit("--class-weights : une classe est absente du train")
        class_weights = (counts.sum() / (len(counts) * counts)).to(device)
        print('Poids des classes :', class_weights.tolist())

    model = Net()
    model.apply(weights_init)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5)

    os.makedirs(os.path.dirname(args.model_path) or '.', exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_acc = -1

    for epoch in range(1, args.epochs + 1):
        train_loss = train(model, train_loader, optimizer, device, epoch, class_weights)
        val_loss, val_acc = validate(model, val_loader, device)
        scheduler.step(val_acc)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Sauvegarder le meilleur modèle
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.model_path)
            print(f'  >> Meilleur modèle sauvegardé (val acc = {val_acc:.1f}%)')

        # Écrit à chaque epoch : rien n'est perdu si Colab se déconnecte
        with open(os.path.join(args.results_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        plot_history(history, os.path.join(args.results_dir, 'courbes.png'))


if __name__ == '__main__':
    main()
