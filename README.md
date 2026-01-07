# Classification d'Images avec Python

Projet de classification d'images utilisant le Deep Learning avec TensorFlow/Keras. Ce projet classifie des images en 10 classes (0-9).

## Fonctionnalités

- ✅ Modèle de Deep Learning (CNN)
- ✅ Data augmentation pour améliorer les performances
- ✅ Entraînement et validation
- ✅ Prédiction sur de nouvelles images
- ✅ Visualisation des résultats
- ✅ Script automatique de préparation du dataset

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Le projet utilise un dataset avec **10 classes** (0-9). Le dataset source se trouve dans :
```
C:\Users\pc\Documents\classification-images\dataset\
```

Chaque classe est organisée dans un dossier numéroté (0, 1, 2, ..., 9).

## Utilisation

### 1. Préparer le dataset

Avant d'entraîner le modèle, vous devez organiser le dataset en divisant les images entre train et validation :

```bash
python prepare_dataset.py
```

Ce script va :
- Lire les images depuis `C:\Users\pc\Documents\classification-images\dataset\`
- Diviser automatiquement les images (80% train, 20% validation)
- Créer la structure `data/train/` et `data/validation/`
- Organiser les images par classe dans chaque dossier

**Structure créée :**
```
data/
  train/
    0/
      image1.jpg
      image2.jpg
      ...
    1/
    2/
    ...
    9/
  validation/
    0/
      image1.jpg
      ...
    1/
    2/
    ...
    9/
```

### 2. Entraîner le modèle

```bash
python train_model.py
```

Le script va :
- Charger les images d'entraînement depuis `data/train/`
- Créer et entraîner un modèle CNN pour 10 classes
- Sauvegarder le modèle dans `image_classifier_model.h5`
- Générer des graphiques d'entraînement dans `training_history.png`

### 3. Faire des prédictions

```bash
python predict.py chemin/vers/image.jpg
```

Exemple :
```bash
python predict.py test_image.jpg
```

Le script affichera les probabilités pour chaque classe (0-9).

## Architecture du modèle

Le modèle utilise une architecture CNN (Convolutional Neural Network) :

- Couches de convolution avec MaxPooling
- Dropout pour éviter le surapprentissage
- Couches fully connected
- Softmax pour la classification multi-classes

## Paramètres configurables

Dans `train_model.py`, vous pouvez modifier :

- `IMG_SIZE` : Taille des images (224x224 par défaut)
- `BATCH_SIZE` : Taille du batch (32 par défaut)
- `EPOCHS` : Nombre d'époques (10 par défaut)
- `NUM_CLASSES` : Nombre de classes (10 par défaut pour les classes 0-9)

Dans `prepare_dataset.py`, vous pouvez modifier :

- `DATASET_SOURCE` : Chemin vers le dataset source
- `VALIDATION_SPLIT` : Ratio de validation (0.2 = 20% par défaut)

## Résultats

Après l'entraînement, vous obtiendrez :

- `image_classifier_model.h5` : Modèle entraîné
- `model_best.h5` : Meilleur modèle (selon la validation)
- `training_history.png` : Graphiques d'entraînement

## Exemple de sortie

### Préparation du dataset
```
🚀 Préparation du dataset...
============================================================
📁 Classes trouvées: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
📊 Ratio train/validation: 80%/20%

✅ Classe 0: 150 images
   → Train: 120 images
   → Validation: 30 images
...
```

### Prédiction
```
🔍 Analyse de l'image: test_image.jpg

📊 Résultats de la classification:
--------------------------------------------------
0               :  2.15% █
1               :  1.23% █
2               :  0.45% 
3               : 85.23% ████████████████████████████████████████
4               :  5.12% ██
5               :  3.21% █
6               :  1.89% █
7               :  0.34% 
8               :  0.12% 
9               :  0.26% 

--------------------------------------------------

✅ Prédiction: 3
🎯 Confiance: 85.23%
```

## Notes

- **Dataset source** : Le dataset doit se trouver dans `C:\Users\pc\Documents\classification-images\dataset\`
- Assurez-vous d'avoir suffisamment d'images pour chaque classe (minimum 100-200 par classe recommandé)
- Les images doivent être en format JPG, PNG, BMP, GIF
- Le script `prepare_dataset.py` divise automatiquement les images (80% train, 20% validation)
- Le modèle peut prendre du temps à s'entraîner selon votre matériel
- Pour de meilleures performances, utilisez un GPU
- Les classes sont numérotées de 0 à 9

## Fichiers du projet

- `prepare_dataset.py` - Script pour organiser le dataset
- `train_model.py` - Script d'entraînement du modèle
- `predict.py` - Script de prédiction sur de nouvelles images
- `requirements.txt` - Dépendances Python
- `data/` - Dossier contenant les données organisées (créé automatiquement)
