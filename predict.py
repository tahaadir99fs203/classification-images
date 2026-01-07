"""
Script de prédiction pour la classification d'images
Charge un modèle entraîné et prédit la classe d'une nouvelle image
"""

import numpy as np
import sys
import os

# Imports TensorFlow/Keras
import tensorflow as tf

# Utiliser tf.keras pour compatibilité avec TensorFlow 2.13+
keras = tf.keras
image = tf.keras.preprocessing.image

# Classes possibles (10 classes pour le dataset 0-9)
CLASS_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

def load_model(model_path='image_classifier_model.h5'):
    """Charge le modèle entraîné"""
    if not os.path.exists(model_path):
        print(f"❌ Erreur: Le modèle {model_path} n'existe pas.")
        print("💡 Entraînez d'abord le modèle avec train_model.py")
        return None
    
    print(f"📦 Chargement du modèle depuis {model_path}...")
    model = keras.models.load_model(model_path)
    print("✅ Modèle chargé avec succès!")
    return model

def preprocess_image(img_path, target_size=(224, 224)):
    """Prépare l'image pour la prédiction"""
    try:
        img = image.load_img(img_path, target_size=target_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Normalisation
        return img_array
    except Exception as e:
        print(f"❌ Erreur lors du chargement de l'image: {e}")
        return None

def predict_image(model, img_path, class_names=CLASS_NAMES):
    """Prédit la classe d'une image"""
    print(f"\n🔍 Analyse de l'image: {img_path}")
    
    # Préparer l'image
    img_array = preprocess_image(img_path)
    if img_array is None:
        return None
    
    # Faire la prédiction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx] * 100
    
    # Afficher les résultats
    print("\n📊 Résultats de la classification:")
    print("-" * 50)
    
    for i, class_name in enumerate(class_names):
        prob = predictions[0][i] * 100
        bar = "█" * int(prob / 2)
        print(f"{class_name:15s}: {prob:5.2f}% {bar}")
    
    print("-" * 50)
    print(f"\n✅ Prédiction: {class_names[predicted_class_idx]}")
    print(f"🎯 Confiance: {confidence:.2f}%")
    
    return {
        'predicted_class': class_names[predicted_class_idx],
        'confidence': confidence,
        'all_predictions': {
            class_names[i]: float(predictions[0][i] * 100) 
            for i in range(len(class_names))
        }
    }

def main():
    """Fonction principale"""
    if len(sys.argv) < 2:
        print("📖 Usage: python predict.py <chemin_vers_image>")
        print("   Exemple: python predict.py test_image.jpg")
        sys.exit(1)
    
    img_path = sys.argv[1]
    
    if not os.path.exists(img_path):
        print(f"❌ Erreur: L'image {img_path} n'existe pas.")
        sys.exit(1)
    
    # Charger le modèle
    model = load_model()
    if model is None:
        sys.exit(1)
    
    # Faire la prédiction
    result = predict_image(model, img_path)
    
    if result:
        print("\n✨ Classification terminée avec succès!")

if __name__ == '__main__':
    main()
