"""
Script d'entraînement pour la classification d'images
Utilise TensorFlow/Keras pour créer un modèle de classification
"""

import numpy as np
import os
import matplotlib.pyplot as plt

# Imports TensorFlow/Keras
import tensorflow as tf

# Utiliser tf.keras pour compatibilité avec TensorFlow 2.13+
keras = tf.keras
layers = tf.keras.layers
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 10  # 10 classes (0-9) pour le dataset de classification

def create_model():
    """Crée un modèle de classification d'images"""
    model = keras.Sequential([
        # Couche de convolution
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Couches fully connected
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(train_dir, validation_dir):
    """Entraîne le modèle avec les données d'entraînement"""
    
    # Data augmentation pour améliorer les performances
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    validation_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    
    # Créer le modèle
    model = create_model()
    
    # Afficher l'architecture du modèle
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'model_best.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )
    ]
    
    # Entraîner le modèle
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        callbacks=callbacks
    )
    
    # Sauvegarder le modèle final
    model.save('image_classifier_model.h5')
    
    # Afficher les graphiques d'entraînement
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """Affiche les graphiques de l'historique d'entraînement"""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs = range(len(acc))
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo', label='Précision entraînement')
    plt.plot(epochs, val_acc, 'b', label='Précision validation')
    plt.title('Précision du modèle')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo', label='Perte entraînement')
    plt.plot(epochs, val_loss, 'b', label='Perte validation')
    plt.title('Perte du modèle')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Graphiques sauvegardés dans training_history.png")

if __name__ == '__main__':
    print("🚀 Démarrage de l'entraînement du modèle de classification d'images")
    print("=" * 60)
    
    # Chemins des dossiers
    train_dir = 'data/train'
    validation_dir = 'data/validation'
    
    # Vérifier que les dossiers existent
    if not os.path.exists(train_dir):
        print(f"⚠️  Le dossier {train_dir} n'existe pas.")
        print("📁 Structure attendue:")
        print("   data/")
        print("     train/")
        print("       0/")
        print("       1/")
        print("       ...")
        print("       9/")
        print("     validation/")
        print("       0/")
        print("       1/")
        print("       ...")
        print("       9/")
        print("\n💡 Exécutez d'abord: python prepare_dataset.py")
        print("   pour organiser le dataset depuis:")
        print("   C:\\Users\\pc\\Documents\\classification-images\\dataset")
    else:
        # Vérifier le nombre de classes
        classes = sorted([d for d in os.listdir(train_dir) 
                        if os.path.isdir(os.path.join(train_dir, d))])
        actual_num_classes = len(classes)
        
        if actual_num_classes != NUM_CLASSES:
            print(f"⚠️  Attention: {actual_num_classes} classes trouvées, mais NUM_CLASSES = {NUM_CLASSES}")
            print(f"   Classes trouvées: {classes}")
            response = input("   Continuer quand même? (o/n): ")
            if response.lower() != 'o':
                print("❌ Arrêt de l'entraînement.")
                exit(1)
        
        print(f"📊 Dataset détecté: {actual_num_classes} classes")
        print(f"   Classes: {classes}\n")
        
        model, history = train_model(train_dir, validation_dir)
        print("\n✅ Modèle entraîné et sauvegardé avec succès!")
        print("📁 Modèle sauvegardé: image_classifier_model.h5")
