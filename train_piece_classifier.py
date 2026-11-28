"""
Train Chess Piece Classifier using Transfer Learning (MobileNetV2)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# =============================
# CONFIG
# =============================
DATA_DIR = "piece_dataset"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Piece classes
CLASSES = ['wp', 'wn', 'wb', 'wr', 'wq', 'wk',
           'bp', 'bn', 'bb', 'br', 'bq', 'bk', 'empty']

NUM_CLASSES = len(CLASSES)

def create_model():
    """
    Create transfer learning model using MobileNetV2
    """
    print("\n🏗️  Building model...")
    
    # Load pre-trained MobileNetV2 (without top classification layer)
    base_model = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Add custom classification head
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    
    # Preprocessing
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    
    # Base model
    x = base_model(x, training=False)
    
    # Custom head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    print(f"✅ Model created: {NUM_CLASSES} classes")
    return model, base_model

def load_data():
    """
    Load training and validation data
    """
    print("\n📂 Loading dataset...")
    
    # Training data
    train_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'train'),
        labels='inferred',
        label_mode='categorical',
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )
    
    # Validation data
    val_ds = keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, 'val'),
        labels='inferred',
        label_mode='categorical',
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=42
    )
    
    # Count samples
    train_count = sum(len(files) for _, _, files in os.walk(os.path.join(DATA_DIR, 'train')))
    val_count = sum(len(files) for _, _, files in os.walk(os.path.join(DATA_DIR, 'val')))
    
    print(f"✅ Training samples: {train_count}")
    print(f"✅ Validation samples: {val_count}")
    
    # Optimize performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Model Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("\n📊 Training history saved: training_history.png")

def train_model(model, train_ds, val_ds, epochs=EPOCHS):
    """
    Train the model
    """
    print(f"\n🎓 Starting training for {epochs} epochs...")
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True
        ),
        # Reduce learning rate
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        ),
        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            'models/piece_classifier_best.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def fine_tune_model(model, base_model, train_ds, val_ds, fine_tune_epochs=20):
    """
    Fine-tune the model by unfreezing top layers
    """
    print("\n🔧 Fine-tuning model...")
    
    # Unfreeze top layers
    base_model.trainable = True
    
    # Freeze all layers except last 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE/10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            'models/piece_classifier_finetuned.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Fine-tune
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def evaluate_model(model, val_ds):
    """
    Evaluate model and create confusion matrix
    """
    print("\n📊 Evaluating model...")
    
    # Evaluate
    loss, accuracy = model.evaluate(val_ds)
    print(f"\n✅ Validation Accuracy: {accuracy*100:.2f}%")
    print(f"✅ Validation Loss: {loss:.4f}")
    
    # Generate predictions for confusion matrix
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report
    import seaborn as sns
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("📊 Confusion matrix saved: confusion_matrix.png")
    
    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    
    return accuracy

def main():
    print("="*60)
    print("🎓 CHESS PIECE CLASSIFIER TRAINING")
    print("="*60)
    
    # Check if dataset exists
    if not os.path.exists(DATA_DIR):
        print(f"\n❌ Dataset not found: {DATA_DIR}")
        print("Run collect_piece_data.py first to create dataset")
        return
    
    # Load data
    train_ds, val_ds = load_data()
    
    # Create model
    model, base_model = create_model()
    
    # Print model summary
    print("\n📋 Model Summary:")
    model.summary()
    
    # Train model
    history1 = train_model(model, train_ds, val_ds, epochs=EPOCHS)
    
    # Plot training history
    plot_training_history(history1)
    
    # Fine-tune (optional but recommended)
    response = input("\n🔧 Fine-tune the model? (y/n): ")
    if response.lower() == 'y':
        history2 = fine_tune_model(model, base_model, train_ds, val_ds, 
                                   fine_tune_epochs=20)
        
        # Plot combined history
        combined_history = {
            'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
            'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
            'loss': history1.history['loss'] + history2.history['loss'],
            'val_loss': history1.history['val_loss'] + history2.history['val_loss']
        }
        
        class History:
            pass
        
        hist = History()
        hist.history = combined_history
        plot_training_history(hist)
    
    # Evaluate
    accuracy = evaluate_model(model, val_ds)
    
    # Save final model
    final_model_path = 'models/piece_classifier.h5'
    model.save(final_model_path)
    print(f"\n💾 Model saved: {final_model_path}")
    
    # Save model info
    with open('models/model_info.txt', 'w') as f:
        f.write(f"Training Date: {datetime.now()}\n")
        f.write(f"Final Validation Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"Classes: {', '.join(CLASSES)}\n")
        f.write(f"Image Size: {IMG_SIZE}\n")
        f.write(f"Total Epochs: {len(history1.history['accuracy'])}\n")
    
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETE!")
    print("="*60)
    print(f"✅ Model accuracy: {accuracy*100:.2f}%")
    print(f"✅ Model saved: {final_model_path}")
    print(f"✅ Ready for integration!")
    print("\n📝 Next steps:")
    print("   1. Test model: python test_piece_classifier.py")
    print("   2. Integrate with GUI: Update chess_game_gui.py")
    print("="*60)

if __name__ == "__main__":
    main()
