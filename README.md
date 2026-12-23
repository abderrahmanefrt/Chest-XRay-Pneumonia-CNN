# X-Ray Vision — Détection de pneumonie par Deep Learning

Classification de radiographies thoraciques (**NORMAL** ou **PNEUMONIA**) avec un réseau de neurones convolutif (CNN) construit *from scratch* en PyTorch.

Le projet part d'un TP sur MNIST, dont la structure est ensuite adaptée à des images médicales.

> ⚠️ Projet pédagogique : ce modèle ne doit pas être utilisé pour un diagnostic médical.

![Exemples du test set](assets/exemples_test.png)

## Structure du projet

```
├── notebooks/
│   ├── 01_mnist_enonce.ipynb      # Énoncé du TP (réseau à compléter)
│   ├── 02_mnist_cnn.ipynb         # TP MNIST complété
│   └── 03_chest_xray_cnn.ipynb    # Adaptation aux radiographies (Google Colab)
├── src/
│   ├── dataset.py                 # Chargement, découpage et transformations
│   ├── model.py                   # Architecture du CNN et initialisation He
│   ├── train.py                   # Entraînement
│   ├── evaluate.py                # Métriques et matrice de confusion
│   └── predict.py                 # Prédiction sur une image
├── tests/                         # Tests automatiques (images synthétiques)
├── assets/                        # Images du README
└── requirements.txt
```

Les scripts de `src/` reprennent le code du notebook 03 : même architecture, mêmes transformations, mêmes hyperparamètres.

## Installation

```bash
git clone https://github.com/abderrahmanefrt/Chest-XRay-Pneumonia-CNN.git
cd Chest-XRay-Pneumonia-CNN
pip install -r requirements.txt
```

## Dataset

Télécharger [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) sur Kaggle et l'extraire ainsi :

```
data/chest_xray/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

Le dossier `val` d'origine ne contient que 16 images. `train` et `val` sont donc fusionnés, puis redécoupés en 85 % / 15 % :

| Train | Validation | Test |
|------:|-----------:|-----:|
| 4448  | 784        | 624  |

## Utilisation

```bash
# Entraîner : écrit models/best_model.pth, results/history.json et results/courbes.png
python -m src.train --data-dir data/chest_xray --epochs 10

# Évaluer sur le test set : métriques, matrice de confusion, exemples de prédictions
python -m src.evaluate --data-dir data/chest_xray

# Prédire sur une ou plusieurs images
python -m src.predict chemin/vers/radio.jpeg
```

Options utiles de `train` : `--batch-size`, `--lr`, `--seed`, `--class-weights` (compense le déséquilibre des classes, désactivé par défaut). Le GPU est utilisé automatiquement s'il est disponible.

### Sur Google Colab

Après avoir choisi un environnement GPU et monté Google Drive :

```python
!git clone https://github.com/abderrahmanefrt/Chest-XRay-Pneumonia-CNN.git
%cd Chest-XRay-Pneumonia-CNN
!python -m src.train --data-dir /content/drive/MyDrive/tp7/chest_xray
!python -m src.evaluate --data-dir /content/drive/MyDrive/tp7/chest_xray
```

## Architecture

Entrée : image en niveaux de gris 224×224.

| Bloc | Couches | Sortie |
|------|---------|--------|
| Conv 1 | Conv 5×5 → BatchNorm → MaxPool → ReLU | 32 × 110 × 110 |
| Conv 2 | Conv 5×5 → Dropout2D (0,25) → BatchNorm → MaxPool → ReLU | 64 × 53 × 53 |
| Conv 3 | Conv 3×3 → Dropout2D (0,25) → BatchNorm → MaxPool → ReLU | 128 × 25 × 25 |
| Flatten | | 80 000 |
| FC 1 | Linear → ReLU → Dropout (0,5) | 512 |
| FC 2 | Linear → ReLU → Dropout (0,5) | 128 |
| FC 3 | Linear → LogSoftmax | 2 |

- **Paramètres :** 41 152 834
- **Initialisation :** He (`kaiming_uniform_`)
- **Loss :** `nll_loss`
- **Optimiseur :** Adam (lr = 0,0003, weight decay = 0,001)
- **Scheduler :** `ReduceLROnPlateau` sur l'accuracy de validation
- **Augmentation :** retournement horizontal, rotation ±10°, luminosité et contraste

## Résultats

Résultats enregistrés dans le notebook 03 (10 epochs, GPU T4, meilleur modèle sur la validation) :

| Ensemble | Accuracy | Loss |
|----------|---------:|-----:|
| Validation | 96,7 % (758/784) | 0,0964 |
| Test | 77,7 % (485/624) | 0,9112 |

![Prédictions sur le test set](assets/predictions_test.png)

### Analyse et limites

- **Écart validation / test.** Le modèle généralise moins bien que la validation ne le laisse croire. Une cause possible est le découpage aléatoire par image : des radios d'un même patient peuvent se trouver à la fois dans le train et dans la validation.
- **Fausses alertes.** Sur les 10 images ci-dessus, toutes NORMAL, 9 sont classées PNEUMONIA. Cet échantillon est petit, mais il suggère un biais vers PNEUMONIA, classe majoritaire à l'entraînement. L'accuracy seule ne suffit donc pas : `src.evaluate` donne la précision et le rappel par classe, la matrice de confusion et le ROC AUC.

### Pistes d'amélioration

- Réentraîner avec `--class-weights` et comparer le rappel de la classe NORMAL
- Découper train et validation par patient
- Réduire la première couche FC, qui concentre presque tous les paramètres
- Comparer avec du transfer learning (ResNet, DenseNet)

## Tests

```bash
python -m pytest
```

Les tests utilisent de fausses images : ils vérifient que le code fonctionne, pas la qualité du modèle.

## Références

- Dataset : Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018
