"""
Face Recognition Model Training - Euclidean Distance Loss
============================================================
Training a face recognition model using:
- 100 images per person from 200+ people
- 100,000+ negative images
- Euclidean distance-based loss with custom distance metric learning
- Optimized batch size for large datasets
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
import json

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    'image_size': 224,
    'batch_size': 256,
    'epochs': 50,
    'learning_rate': 0.001,
    'embedding_dim': 128,
    'num_people': 200,
    'images_per_person': 100,
    'negative_images': 100000,
    'validation_split': 0.2,
    'positive_distance_threshold': 0.5,  # Target distance for same person
    'negative_distance_threshold': 2.0,  # Target distance for different people
    'seed': 42,
}

# ============================================================
# EUCLIDEAN DISTANCE LOSS FUNCTION
# ============================================================

class EuclideanDistanceLoss(keras.losses.Loss):
    """
    Custom Euclidean Distance Loss
    
    Encourages:
    - Small distances for same person (positive pairs)
    - Large distances for different people (negative pairs)
    """
    
    def __init__(self, 
                 positive_threshold=0.5,
                 negative_threshold=2.0,
                 name='euclidean_distance_loss'):
        super().__init__(name=name)
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
    
    def call(self, y_true, distances):
        """
        Calculate Euclidean distance-based loss
        
        Args:
            y_true: Binary labels (1 = same person, 0 = different people)
            distances: Euclidean distances between embeddings
        
        Returns:
            loss: Scalar distance loss value
        """
        y_true = tf.cast(y_true, tf.float32)
        distances = tf.cast(distances, tf.float32)
        
        if len(distances.shape) > 1:
            distances = tf.squeeze(distances, axis=-1)
        
        # Loss for positive pairs: minimize distance toward threshold
        positive_loss = y_true * tf.square(
            tf.maximum(distances - self.positive_threshold, 0.0)
        )
        
        # Loss for negative pairs: push distance away from positive threshold
        negative_loss = (1.0 - y_true) * tf.square(
            tf.maximum(self.negative_threshold - distances, 0.0)
        )
        
        total_loss = positive_loss + negative_loss
        
        return tf.reduce_mean(total_loss)

# ============================================================
# DATA LOADING AND PREPROCESSING
# ============================================================

class EuclideanDistanceDataGenerator:
    """Custom data generator for Euclidean distance-based training"""
    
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
    
    def load_positive_pairs(self):
        """Load positive pairs (same person)"""
        image_list_1 = []
        image_list_2 = []
        labels = []
        
        for person_idx in range(self.num_people):
            person_dir = os.path.join(self.positive_dir, f'person_{person_idx}')
            if not os.path.exists(person_dir):
                continue
            
            image_files = [f for f in os.listdir(person_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            sampled_images = np.random.choice(
                image_files, 
                size=min(self.images_per_person, len(image_files)), 
                replace=False
            )
            
            for i in range(0, len(sampled_images)-1, 2):
                img1_path = os.path.join(person_dir, sampled_images[i])
                img2_path = os.path.join(person_dir, sampled_images[i+1])
                
                img1 = self.load_image(img1_path)
                img2 = self.load_image(img2_path)
                
                if img1 is not None and img2 is not None:
                    image_list_1.append(img1)
                    image_list_2.append(img2)
                    labels.append(1)
        
        positive_pairs = np.stack([image_list_1, image_list_2], axis=1)
        return positive_pairs, np.array(labels)

    def load_negative_pairs(self):
        """Load negative pairs (different people)"""
        image_list_1 = []
        image_list_2 = []
        labels = []
        
        negative_files = [f for f in os.listdir(self.negative_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        sampled_negatives = np.random.choice(
            negative_files,
            size=min(self.negative_images, len(negative_files)),
            replace=False
        )
        
        person_dirs = [os.path.join(self.positive_dir, f'person_{i}') 
                    for i in range(self.num_people)]
        
        for neg_file in sampled_negatives[:len(sampled_negatives)//2]:
            neg_path = os.path.join(self.negative_dir, neg_file)
            neg_img = self.load_image(neg_path)
            
            if neg_img is not None:
                pos_person_dir = np.random.choice(person_dirs)
                if os.path.exists(pos_person_dir):
                    pos_files = [f for f in os.listdir(pos_person_dir) 
                                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if pos_files:
                        pos_file = np.random.choice(pos_files)
                        pos_path = os.path.join(pos_person_dir, pos_file)
                        pos_img = self.load_image(pos_path)
                        
                        if pos_img is not None:
                            image_list_1.append(pos_img)
                            image_list_2.append(neg_img)
                            labels.append(0)
        
        negative_pairs = np.stack([image_list_1, image_list_2], axis=1)
        return negative_pairs, np.array(labels)
    
    def create_dataset(self):
        """Create complete training dataset"""
        print("Loading positive pairs...")
        positive_pairs, positive_labels = self.load_positive_pairs()
        
        print("Loading negative pairs...")
        negative_pairs, negative_labels = self.load_negative_pairs()
        
        all_pairs = np.concatenate([positive_pairs, negative_pairs], axis=0)
        all_labels = np.concatenate([positive_labels, negative_labels], axis=0)
        
        shuffle_idx = np.random.permutation(len(all_labels))
        all_pairs = all_pairs[shuffle_idx]
        all_labels = all_labels[shuffle_idx]
        
        print(f"Total pairs: {len(all_labels)}")
        print(f"Positive pairs: {np.sum(all_labels)}")
        print(f"Negative pairs: {len(all_labels) - np.sum(all_labels)}")
        
        return all_pairs, all_labels

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_embedding_network(image_size, embedding_dim):
    """Build embedding network for Euclidean distance learning"""
    
    model = models.Sequential([
        layers.Input(shape=(image_size, image_size, 3)),
        
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.BatchNormalization(),
        
        layers.Dense(embedding_dim),
        layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name='l2_normalization'),
    ], name='embedding_network_euclidean')
    
    return model

def build_euclidean_distance_model(image_size, embedding_dim):
    """Build Siamese network for Euclidean distance metric learning"""
    
    embedding_model = build_embedding_network(image_size, embedding_dim)
    
    input_1 = layers.Input(shape=(image_size, image_size, 3), name='image_1')
    input_2 = layers.Input(shape=(image_size, image_size, 3), name='image_2')
    
    embedding_1 = embedding_model(input_1)
    embedding_2 = embedding_model(input_2)
    
    distance = layers.Lambda(
        lambda x: tf.math.sqrt(
            tf.math.reduce_sum(
                tf.math.square(x[0] - x[1]), 
                axis=1, 
                keepdims=True
            ) + 1e-6
        ),
        name='euclidean_distance'
    )([embedding_1, embedding_2])
    
    siamese_model = models.Model(
        inputs=[input_1, input_2],
        outputs=distance,
        name='siamese_euclidean_distance'
    )
    
    return siamese_model, embedding_model

# ============================================================
# TRAINING
# ============================================================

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
    ]
    
    return callbacks

def train_model(model, train_pairs, train_labels, config, model_name='euclidean_distance'):
    """Train the Euclidean distance model"""
    
    callbacks = create_callbacks(model_name)
    
    model.compile(
        optimizer=Adam(learning_rate=config['learning_rate']),
        loss=EuclideanDistanceLoss(
            positive_threshold=config['positive_distance_threshold'],
            negative_threshold=config['negative_distance_threshold']
        ),
        metrics=['accuracy',
                keras.metrics.AUC(name='auc'),
                keras.metrics.MeanAbsoluteError(name='mae')]
    )
    
    print("\n" + "="*70)
    print("EUCLIDEAN DISTANCE MODEL SUMMARY")
    print("="*70)
    model.summary()
    
    print("\n" + "="*70)
    print("STARTING EUCLIDEAN DISTANCE TRAINING")
    print("="*70)
    
    history = model.fit(
        x=[train_pairs[:, 0], train_pairs[:, 1]],
        y=train_labels,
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
    print("FACE RECOGNITION - EUCLIDEAN DISTANCE METRIC LEARNING")
    print("="*70)
    print(f"Configuration: {json.dumps(CONFIG, indent=2)}")
    print("="*70)
    
    positive_dir = './biometric_training/face/positive'
    negative_dir = './biometric_training/face/negative'
    
    if not os.path.exists(positive_dir) or not os.path.exists(negative_dir):
        print("\n⚠️  ERROR: Data directories not found!")
        return
    
    print("\n📂 Loading dataset...")
    data_gen = EuclideanDistanceDataGenerator(
        positive_dir=positive_dir,
        negative_dir=negative_dir,
        image_size=CONFIG['image_size'],
        batch_size=CONFIG['batch_size'],
        num_people=CONFIG['num_people'],
        images_per_person=CONFIG['images_per_person'],
        negative_images=CONFIG['negative_images']
    )
    
    train_pairs, train_labels = data_gen.create_dataset()
    
    print("\n🏗️  Building model...")
    model, embedding_model = build_euclidean_distance_model(
        image_size=CONFIG['image_size'],
        embedding_dim=CONFIG['embedding_dim']
    )
    
    print("\n🚀 Training model...")
    history = train_model(
        model=model,
        train_pairs=train_pairs,
        train_labels=train_labels,
        config=CONFIG,
        model_name='euclidean_distance'
    )
    
    model.save('models/siamese_euclidean_distance_final.keras')
    embedding_model.save('models/embedding_network_euclidean.keras')
    
    print("\n✅ Training completed!")
    plot_training_history(history)

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(history.history['loss'], label='Training Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Euclidean Distance Loss')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(history.history['auc'], label='Training AUC')
    axes[1, 0].plot(history.history['val_auc'], label='Validation AUC')
    axes[1, 0].set_title('Model AUC')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(history.history['mae'], label='Training MAE')
    axes[1, 1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1, 1].set_title('Mean Absolute Error')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history_euclidean.png', dpi=300, bbox_inches='tight')
    print("📊 Training history saved to: training_history_euclidean.png")

if __name__ == '__main__':
    main()