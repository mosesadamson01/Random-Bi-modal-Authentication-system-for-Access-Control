"""
Face Recognition Model Training - ArcFace Architecture
============================================================
Training a face recognition model using:
- 100 images per person from 200+ people
- 100,000+ negative images
- ArcFace loss (Additive Angular Margin)
- State-of-the-art face recognition architecture
- Optimized batch size for large datasets
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
import json
import math

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    'image_size': 224,
    'batch_size': 256,
    'epochs': 50,
    'learning_rate': 0.001,
    'embedding_dim': 128,
    'num_classes': 200,  # Number of people
    'images_per_person': 100,
    'negative_images': 100000,
    'validation_split': 0.2,
    'arcface_margin': 0.5,  # Angular margin (in radians)
    'arcface_scale': 30.0,  # Scale factor for numerical stability
    'seed': 42,
}

# ============================================================
# ARCFACE LOSS FUNCTION
# ============================================================

class ArcFaceLoss(keras.losses.Loss):
    """
    ArcFace Loss (Additive Angular Margin)
    
    Reference: ArcFace: Additive Angular Margin Loss for Deep Face Recognition
    https://arxiv.org/abs/1801.07698
    
    Loss = -log(exp(s*cos(theta_yi + m)) / (exp(s*cos(theta_yi + m)) + sum(exp(s*cos(theta_j)))))
    
    Where:
    - s: scale factor (typically 30-64)
    - theta: angle between embedding and weight vector
    - m: angular margin (typically 0.5)
    - yi: true class
    - j: other classes
    """
    
    def __init__(self, num_classes, margin=0.5, scale=30.0, name='arcface_loss'):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
    
    def call(self, y_true, logits):
        """
        Calculate ArcFace loss
        
        Args:
            y_true: One-hot encoded class labels (batch_size, num_classes)
            logits: Pre-normalized logits from model (batch_size, num_classes)
        
        Returns:
            loss: Scalar ArcFace loss value
        """
        y_true = tf.cast(y_true, tf.float32)
        logits = tf.cast(logits, tf.float32)
        
        # Get cosine similarities (logits are already normalized)
        cosine = logits
        
        # Clip cosine to avoid numerical issues
        cosine = tf.clip_by_value(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
        
        # Calculate angle from cosine
        theta = tf.acos(cosine)
        
        # Add margin to the angle of the correct class
        # theta_yi + m (for true class)
        theta_m = theta + self.margin * y_true
        
        # Calculate new cosine with added margin
        cos_theta_m = tf.cos(theta_m)
        
        # Scale and apply log-softmax
        scaled_logits = self.scale * cos_theta_m
        
        # Calculate cross-entropy loss
        loss = keras.losses.categorical_crossentropy(
            y_true, scaled_logits, from_logits=True
        )
        
        return tf.reduce_mean(loss)

# ============================================================
# DATA LOADING AND PREPROCESSING
# ============================================================

class ArcFaceDataGenerator:
    """Custom data generator for ArcFace training"""
    
    def __init__(self, positive_dir, negative_dir, image_size, batch_size, 
                 num_people, images_per_person, negative_images):
        self.positive_dir = positive_dir
        self.negative_dir = negative_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_people = num_people
        self.images_per_person = images_per_person
        self.negative_images = negative_images
        self.seed = CONFIG['seed']
        
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)
        
    def load_image(self, image_path):
        """Load and preprocess a single image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = image.astype('float32') / 255.0
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def load_images_with_labels(self):
        """Load all images with their person labels"""
        images = []
        labels = []
        
        for person_idx in range(self.num_people):
            person_dir = os.path.join(self.positive_dir, f'user_{person_idx}')
            if not os.path.exists(person_dir):
                continue
            
            image_files = [f for f in os.listdir(person_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            sampled_images = np.random.choice(
                image_files, 
                size=min(self.images_per_person, len(image_files)), 
                replace=False
            )
            
            for img_file in sampled_images:
                img_path = os.path.join(person_dir, img_file)
                img = self.load_image(img_path)
                
                if img is not None:
                    images.append(img)
                    labels.append(person_idx)
        
        return np.array(images), np.array(labels)
    
    def create_dataset(self):
        """Create training dataset"""
        print("Loading images with labels...")
        images, labels = self.load_images_with_labels()
        
        # Shuffle
        shuffle_idx = np.random.permutation(len(labels))
        images = images[shuffle_idx]
        labels = labels[shuffle_idx]
        
        print(f"Total images: {len(labels)}")
        print(f"Unique people: {len(np.unique(labels))}")
        print(f"Images per person (avg): {len(labels) / len(np.unique(labels)):.1f}")
        
        return images, labels

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_embedding_network(image_size, embedding_dim):
    """Build embedding network for ArcFace"""
    
    model = models.Sequential([
        layers.Input(shape=(image_size, image_size, 3)),
        
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(embedding_dim),
        # L2 normalization for ArcFace
        layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name='l2_normalization'),
    ], name='embedding_network_arcface')
    
    return model

def build_arcface_model(image_size, embedding_dim, num_classes):
    """
    Build ArcFace model
    
    Architecture:
    1. CNN feature extraction
    2. Embedding layer with L2 normalization
    3. Fully connected layer with L2 normalized weights
    4. ArcFace loss with angular margin
    """
    
    embedding_network = build_embedding_network(image_size, embedding_dim)
    
    image_input = layers.Input(shape=(image_size, image_size, 3), name='image_input')
    
    embedding = embedding_network(image_input)
    
    # ArcFace Head: Dense layer with L2 normalized weights
    class_weights = layers.Dense(
        num_classes,
        kernel_initializer='glorot_uniform',
        use_bias=False,
        name='arcface_logits'
    )(embedding)
    
    # L2 normalize the weights
    class_weights = layers.Lambda(
        lambda x: tf.math.l2_normalize(x, axis=1),
        name='normalized_logits'
    )(class_weights)
    
    arcface_model = models.Model(
        inputs=image_input,
        outputs=class_weights,
        name='arcface_model'
    )
    
    return arcface_model, embedding_network

# ============================================================
# TRAINING
# ============================================================

class MetricsCallback(keras.callbacks.Callback):
    """Custom callback to log ArcFace-specific metrics"""
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            print(f"\nEpoch {epoch + 1} - Loss: {logs.get('loss', 0):.4f}, "
                  f"Accuracy: {logs.get('accuracy', 0):.4f}")

def create_callbacks(model_name):
    """Create training callbacks"""
    
    log_dir = f'logs/{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    callbacks = [
        ModelCheckpoint(
            filepath=f'models/{model_name}_best.h5',
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq='epoch'
        ),
        MetricsCallback(),
    ]
    
    return callbacks

def train_model(model, images, labels, config, model_name='arcface'):
    """Train the ArcFace model"""
    
    callbacks = create_callbacks(model_name)
    
    # Convert labels to one-hot encoding
    labels_onehot = keras.utils.to_categorical(labels, num_classes=config['num_classes'])
    
    model.compile(
        optimizer=SGD(learning_rate=config['learning_rate'], momentum=0.9),
        loss=ArcFaceLoss(
            num_classes=config['num_classes'],
            margin=config['arcface_margin'],
            scale=config['arcface_scale']
        ),
        metrics=['accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')]
    )
    
    print("\n" + "="*70)
    print("ARCFACE MODEL SUMMARY")
    print("="*70)
    model.summary()
    
    print("\n" + "="*70)
    print("STARTING ARCFACE TRAINING")
    print("="*70)
    print(f"ArcFace Configuration:")
    print(f"  - Margin (m): {config['arcface_margin']:.4f} radians")
    print(f"  - Scale (s): {config['arcface_scale']:.1f}")
    print(f"  - Number of classes: {config['num_classes']}")
    print(f"  - Embedding dimension: {config['embedding_dim']}")
    print("="*70)
    
    history = model.fit(
        images,
        labels_onehot,
        batch_size=config['batch_size'],
        epochs=config['epochs'],
        validation_split=config['validation_split'],
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main training pipeline"""
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    print("\n" + "="*70)
    print("FACE RECOGNITION - ARCFACE ARCHITECTURE")
    print("="*70)
    print("ArcFace: Additive Angular Margin Loss for Deep Face Recognition")
    print("Reference: https://arxiv.org/abs/1801.07698")
    print("="*70)
    print(f"Configuration: {json.dumps(CONFIG, indent=2)}")
    print("="*70)
    
    positive_dir = './biometric_training/face/positive'
    negative_dir = './biometric_training/face/negative'
    
    if not os.path.exists(positive_dir) or not os.path.exists(negative_dir):
        print("\n⚠️  ERROR: Data directories not found!")
        print(f"Expected structure:")
        print(f"  {positive_dir}/person_0/*.jpg")
        print(f"  {positive_dir}/person_1/*.jpg")
        print(f"  ... (200+ people)")
        print(f"  {negative_dir}/*.jpg (100k+ images)")
        return
    
    print("\n📂 Loading dataset...")
    data_gen = ArcFaceDataGenerator(
        positive_dir=positive_dir,
        negative_dir=negative_dir,
        image_size=CONFIG['image_size'],
        batch_size=CONFIG['batch_size'],
        num_people=CONFIG['num_classes'],
        images_per_person=CONFIG['images_per_person'],
        negative_images=CONFIG['negative_images']
    )
    
    images, labels = data_gen.create_dataset()
    
    print("\n🏗️  Building ArcFace model...")
    model, embedding_model = build_arcface_model(
        image_size=CONFIG['image_size'],
        embedding_dim=CONFIG['embedding_dim'],
        num_classes=CONFIG['num_classes']
    )
    
    print("\n🚀 Training ArcFace model...")
    history = train_model(
        model=model,
        images=images,
        labels=labels,
        config=CONFIG,
        model_name='arcface'
    )
    
    model.save('models/arcface_final.keras')
    embedding_model.save('models/embedding_network_arcface.keras')
    
    print("\n✅ ArcFace training completed!")
    print(f"Models saved to: ./models/")
    print("\nModel files:")
    print("  - arcface_final.keras: Full ArcFace model for training/inference")
    print("  - embedding_network_arcface.keras: Pure embedding extractor for face recognition")
    
    plot_training_history(history)

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(history.history['loss'], label='Training Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('ArcFace Loss')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Top-1 Accuracy')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(history.history['top_5_accuracy'], label='Training Top-5 Accuracy')
    axes[1, 0].plot(history.history['val_top_5_accuracy'], label='Validation Top-5 Accuracy')
    axes[1, 0].set_title('Top-5 Accuracy')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].text(0.5, 0.7, 'ArcFace Training Configuration', 
                   ha='center', va='center', fontsize=14, weight='bold',
                   transform=axes[1, 1].transAxes)
    
    config_text = f"""
Margin (m): {CONFIG['arcface_margin']:.4f} radians
Scale (s): {CONFIG['arcface_scale']:.1f}
Embedding Dim: {CONFIG['embedding_dim']}
Number of Classes: {CONFIG['num_classes']}
Batch Size: {CONFIG['batch_size']}
Epochs: {CONFIG['epochs']}
Learning Rate: {CONFIG['learning_rate']}
    """
    
    axes[1, 1].text(0.5, 0.3, config_text, 
                   ha='center', va='center', fontsize=11, family='monospace',
                   transform=axes[1, 1].transAxes)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('training_history_arcface.png', dpi=300, bbox_inches='tight')
    print("📊 Training history plot saved to: training_history_arcface.png")

if __name__ == '__main__':
    main()