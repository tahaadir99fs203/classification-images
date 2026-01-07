"""
Script pour préparer le dataset en le divisant en train et validation
Organise les images du dataset dans les dossiers train/ et validation/
"""

import os
import shutil
from pathlib import Path
import random

# Configuration
DATASET_SOURCE = r'C:\Users\pc\Documents\classification-images\dataset'
TRAIN_DIR = 'data/train'
VALIDATION_DIR = 'data/validation'
VALIDATION_SPLIT = 0.2  # 20% pour la validation, 80% pour l'entraînement

def prepare_dataset():
    """Prépare le dataset en divisant en train et validation"""
    
    print("🚀 Préparation du dataset...")
    print("=" * 60)
    
    # Vérifier que le dataset source existe
    if not os.path.exists(DATASET_SOURCE):
        print(f"❌ Erreur: Le dossier source {DATASET_SOURCE} n'existe pas.")
        print("💡 Vérifiez le chemin dans prepare_dataset.py")
        return False
    
    # Créer les dossiers de destination
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VALIDATION_DIR, exist_ok=True)
    
    # Parcourir chaque classe (dossiers 0-9)
    classes = sorted([d for d in os.listdir(DATASET_SOURCE) 
                     if os.path.isdir(os.path.join(DATASET_SOURCE, d))])
    
    print(f"📁 Classes trouvées: {classes}")
    print(f"📊 Ratio train/validation: {1-VALIDATION_SPLIT:.0%}/{VALIDATION_SPLIT:.0%}\n")
    
    total_images = 0
    total_train = 0
    total_validation = 0
    
    for class_name in classes:
        class_path = os.path.join(DATASET_SOURCE, class_name)
        
        # Obtenir toutes les images de cette classe
        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']:
            images.extend(Path(class_path).glob(ext))
            images.extend(Path(class_path).glob(ext.upper()))
        
        if not images:
            print(f"⚠️  Aucune image trouvée dans la classe {class_name}")
            continue
        
        # Mélanger les images
        random.shuffle(images)
        
        # Calculer le nombre d'images pour la validation
        num_validation = int(len(images) * VALIDATION_SPLIT)
        num_train = len(images) - num_validation
        
        # Créer les dossiers pour cette classe
        train_class_dir = os.path.join(TRAIN_DIR, class_name)
        validation_class_dir = os.path.join(VALIDATION_DIR, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(validation_class_dir, exist_ok=True)
        
        # Copier les images dans train
        for img in images[:num_train]:
            shutil.copy2(img, train_class_dir)
        
        # Copier les images dans validation
        for img in images[num_train:]:
            shutil.copy2(img, validation_class_dir)
        
        total_images += len(images)
        total_train += num_train
        total_validation += num_validation
        
        print(f"✅ Classe {class_name}: {len(images)} images")
        print(f"   → Train: {num_train} images")
        print(f"   → Validation: {num_validation} images")
    
    print("\n" + "=" * 60)
    print(f"📊 Résumé:")
    print(f"   Total d'images: {total_images}")
    print(f"   Images d'entraînement: {total_train}")
    print(f"   Images de validation: {total_validation}")
    print(f"\n✅ Dataset préparé avec succès!")
    print(f"📁 Dossiers créés:")
    print(f"   - {TRAIN_DIR}")
    print(f"   - {VALIDATION_DIR}")
    
    return True

if __name__ == '__main__':
    # Fixer la seed pour la reproductibilité
    random.seed(42)
    
    success = prepare_dataset()
    
    if success:
        print("\n💡 Vous pouvez maintenant lancer l'entraînement avec:")
        print("   python train_model.py")
    else:
        print("\n❌ Erreur lors de la préparation du dataset.")
