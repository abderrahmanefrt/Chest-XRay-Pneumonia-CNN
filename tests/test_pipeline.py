"""Tests sur de fausses images : vérifient le code, pas la qualité du modèle."""
import json
import os
import tempfile

import numpy as np
import pytest
import torch
from PIL import Image

from src import evaluate, predict, train
from src.dataset import CLASS_NAMES, get_train_val_loaders
from src.model import Net


@pytest.fixture
def workdir():
    # Pas tmp_path : pytest garderait les modèles (~160 Mo) de plusieurs exécutions
    with tempfile.TemporaryDirectory() as root:
        rng = np.random.default_rng(0)
        for split, n in [('train', 8), ('val', 2), ('test', 3)]:
            for value, name in zip((60, 180), CLASS_NAMES):
                folder = os.path.join(root, 'data', split, name)
                os.makedirs(folder)
                for i in range(n):
                    pixels = rng.integers(value - 40, value + 40, (64, 80), dtype=np.uint8)
                    Image.fromarray(pixels).save(os.path.join(folder, f'{i}.jpeg'))
        yield root


def test_model_matches_notebook():
    model = Net().eval()
    assert model._flat_size == 80000
    assert sum(p.numel() for p in model.parameters()) == 41152834
    out = model(torch.randn(2, 1, 224, 224))
    assert out.shape == (2, 2)
    assert torch.allclose(out.exp().sum(dim=1), torch.ones(2))


def test_split_sizes_and_class_counts(workdir):
    train_loader, val_loader, counts = get_train_val_loaders(
        os.path.join(workdir, 'data'), num_workers=0)
    assert (len(train_loader.dataset), len(val_loader.dataset)) == (17, 3)
    labels = [label for _, label in train_loader.dataset.subset]
    assert counts.tolist() == [labels.count(0), labels.count(1)]


def test_train_evaluate_predict(workdir, capsys):
    data = os.path.join(workdir, 'data')
    model_path = os.path.join(workdir, 'models', 'best_model.pth')
    results = os.path.join(workdir, 'results')
    common = ['--data-dir', data, '--model-path', model_path, '--results-dir', results,
              '--batch-size', '4', '--num-workers', '0']

    train.main(common + ['--epochs', '1', '--class-weights'])
    evaluate.main(common)
    assert {'history.json', 'courbes.png', 'metrics.json', 'matrice_confusion.png',
            'predictions.png'} <= set(os.listdir(results))
    with open(os.path.join(results, 'metrics.json')) as f:
        assert 0 <= json.load(f)['accuracy'] <= 1

    capsys.readouterr()
    predict.main([os.path.join(data, 'test', 'NORMAL', '0.jpeg'), '--model-path', model_path])
    out = capsys.readouterr().out
    assert any(f': {name} (' in out for name in CLASS_NAMES)
