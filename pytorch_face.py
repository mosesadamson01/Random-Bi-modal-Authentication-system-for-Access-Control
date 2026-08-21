import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================
image_size = (224, 224)
batch_size = 32
epochs = 40
learning_rate = 0.0004
embedding_dim = 128
num_classes = 202
validation_split = 0.2
seed = 42
augmentation_enabled = True

POSITIVE_DIR = 'face/positive'
NEGATIVE_DIR = 'face/negative'
CHECKPOINT_DIR = 'checkpoints'
RESULTS_DIR = 'training_results'
MODELS_DIR = 'saved_models'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================
# LOSS FUNCTIONS
# ============================================================
class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Networks
    y_true = 1 for Genuine (Same Person), 0 for Imposter (Different)
    """
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, y_pred, y_true):
        y_true = y_true.float()
        # y_pred shape: [batch_size, 1] -> squeeze to [batch_size]
        y_pred = y_pred.squeeze(1)
        same_loss = y_true * torch.square(y_pred)
        diff_loss = (1.0 - y_true) * torch.square(torch.clamp(self.margin - y_pred, min=0.0))
        return torch.mean(same_loss + diff_loss)


class CosineSiameseLoss(nn.Module):
    """Binary Cross Entropy Loss for Cosine Siamese Networks"""
    def __init__(self):
        super(CosineSiameseLoss, self).__init__()
        self.criterion = nn.BCELoss()

    def forward(self, y_pred, y_true):
        y_true = y_true.float()
        # y_pred shape: [batch_size, 1] -> squeeze to [batch_size]
        y_pred = y_pred.squeeze(1)
        # Clamp to avoid numerical issues with BCE
        y_pred = torch.clamp(y_pred, 1e-7, 1.0 - 1e-7)
        return self.criterion(y_pred, y_true)


class ArcFaceLoss(nn.Module):
    """ArcFace Loss for face recognition"""
    def __init__(self, num_classes, embedding_dim, s=64.0, m=0.50):
        super(ArcFaceLoss, self).__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, embeddings, labels):
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        weights = torch.nn.functional.normalize(self.weight, p=2, dim=1)
        
        cos_theta = torch.matmul(embeddings, weights.t())
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        
        theta = torch.acos(cos_theta)
        target_cos_theta = torch.cos(theta + self.m)
        
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.unsqueeze(1), 1)
        
        output = (one_hot * target_cos_theta) + ((1.0 - one_hot) * cos_theta)
        output = output * self.s
        
        return self.criterion(output, labels)


# ============================================================
# DATA AUGMENTATION
# ============================================================
class ImageAugmentor:
    def __init__(self, enable_augmentation=True):
        self.enable_augmentation = enable_augmentation

    def augment_image(self, image):
        if not self.enable_augmentation or np.random.random() > 0.6:
            return image

        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
        if np.random.random() > 0.6:
            brightness = np.random.uniform(0.8, 1.2)
            image = np.clip(image * brightness, 0, 1)
        if np.random.random() > 0.6:
            angle = np.random.uniform(-10, 10)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if np.random.random() > 0.7:
            image = cv2.GaussianBlur(image, (3, 3), np.random.uniform(0.1, 2.0))
        
        return np.clip(image, 0, 1)


# ============================================================
# ON-THE-FLY PAIR GENERATION DATASET
# ============================================================
class OnTheFlyPairwiseDataset(Dataset):
    """Generate pairs on-the-fly without storing them - MEMORY EFFICIENT"""
    def __init__(self, image_paths, labels, negative_paths, image_size, augmentor, num_samples=10000):
        self.image_paths = image_paths
        self.labels = np.array(labels)
        self.negative_paths = negative_paths
        self.image_size = image_size
        self.augmentor = augmentor
        self.num_samples = num_samples
        
        # Pre-compute positive indices per person
        self.person_indices = {}
        for i, label in enumerate(self.labels):
            if label not in self.person_indices:
                self.person_indices[label] = []
            self.person_indices[label].append(i)

    def __len__(self):
        return self.num_samples

    def load_image(self, image_path):
        try:
            raw_img = cv2.imread(image_path)
            if raw_img is None:
                return np.zeros((*self.image_size, 3), dtype='float32')
            image = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, self.image_size)
            return image.astype('float32') / 255.0
        except:
            return np.zeros((*self.image_size, 3), dtype='float32')

    def __getitem__(self, idx):
        # Randomly decide: positive or negative pair (50/50)
        is_positive = np.random.rand() > 0.5
        
        if is_positive:
            # Generate positive pair (same person)
            person_id = np.random.choice(list(self.person_indices.keys()))
            indices = self.person_indices[person_id]
            
            if len(indices) < 2:
                # Fallback to negative pair if only 1 image per person
                is_positive = False
            else:
                idx1, idx2 = np.random.choice(indices, 2, replace=False)
        
        if not is_positive:
            # Generate negative pair (different people or negative image)
            if np.random.rand() > 0.5 and len(self.negative_paths) > 0:
                # Positive vs Negative image
                idx1 = np.random.randint(0, len(self.image_paths))
                idx2 = np.random.randint(0, len(self.negative_paths))
                
                img_a = self.load_image(self.image_paths[idx1])
                img_b = self.load_image(self.negative_paths[idx2])
            else:
                # Different people
                person_id1 = np.random.choice(list(self.person_indices.keys()))
                person_id2 = np.random.choice(list(self.person_indices.keys()))
                
                while person_id1 == person_id2:
                    person_id2 = np.random.choice(list(self.person_indices.keys()))
                
                idx1 = np.random.choice(self.person_indices[person_id1])
                idx2 = np.random.choice(self.person_indices[person_id2])
                
                img_a = self.load_image(self.image_paths[idx1])
                img_b = self.load_image(self.image_paths[idx2])
        else:
            img_a = self.load_image(self.image_paths[idx1])
            img_b = self.load_image(self.image_paths[idx2])
        
        # Augment
        img_a = self.augmentor.augment_image(img_a.copy())
        img_b = self.augmentor.augment_image(img_b.copy())
        
        # Convert to tensors
        img_a = torch.from_numpy(img_a).permute(2, 0, 1).float()
        img_b = torch.from_numpy(img_b).permute(2, 0, 1).float()
        
        label = torch.tensor(1.0 if is_positive else 0.0, dtype=torch.float32)
        
        return img_a, img_b, label


class ArcFaceDataset(Dataset):
    """Dataset for ArcFace training - LAZY LOADING"""
    def __init__(self, image_paths, labels, image_size, augmentor):
        self.image_paths = image_paths
        self.labels = labels
        self.image_size = image_size
        self.augmentor = augmentor

    def __len__(self):
        return len(self.image_paths)

    def load_image(self, image_path):
        try:
            raw_img = cv2.imread(image_path)
            if raw_img is None:
                return np.zeros((*self.image_size, 3), dtype='float32')
            image = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, self.image_size)
            return image.astype('float32') / 255.0
        except:
            return np.zeros((*self.image_size, 3), dtype='float32')

    def __getitem__(self, idx):
        img = self.load_image(self.image_paths[idx])
        img = self.augmentor.augment_image(img.copy())
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label


# ============================================================
# DATA LOADING
# ============================================================
class BiometricDataGenerator:
    def __init__(self, positive_dir, negative_dir, image_size, validation_split=0.2, augmentation_enabled=True):
        self.positive_dir = positive_dir
        self.negative_dir = negative_dir
        self.image_size = image_size
        self.validation_split = validation_split
        self.positive_paths = []
        self.positive_labels = []
        self.negative_paths = []
        self.augmentor = ImageAugmentor(enable_augmentation=augmentation_enabled)

    def load_image_paths(self):
        """Load image paths instead of images"""
        print(f"\n📂 Scanning positive dataset from {self.positive_dir}...")
        if not os.path.exists(self.positive_dir):
            return False

        person_count = 0
        for person_name in sorted(os.listdir(self.positive_dir)):
            person_path = os.path.join(self.positive_dir, person_name)
            if not os.path.isdir(person_path):
                continue
            image_files = [f for f in os.listdir(person_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            for img_file in image_files:
                self.positive_paths.append(os.path.join(person_path, img_file))
                self.positive_labels.append(person_count)
            person_count += 1
        
        print(f"✓ Found {len(self.positive_paths)} positive images from {person_count} people")
        return len(self.positive_paths) > 0

    def load_negative_paths(self, limit=100000):
        """Load negative image paths"""
        print(f"📂 Scanning negative dataset from {self.negative_dir}...")
        if not os.path.exists(self.negative_dir):
            print(f"⚠️  Negative directory not found")
            return False
        count = 0
        for img_file in os.listdir(self.negative_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            self.negative_paths.append(os.path.join(self.negative_dir, img_file))
            count += 1
            if count >= limit:
                break
        
        print(f"✓ Found {len(self.negative_paths)} negative images")
        return len(self.negative_paths) > 0


# ============================================================
# MODEL ARCHITECTURES
# ============================================================
class BackboneEncoder(nn.Module):
    """Feature extraction backbone"""
    def __init__(self, embedding_dim=128):
        super(BackboneEncoder, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=10, padding='same')
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.2)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=7, padding='same')
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.2)

        self.conv3 = nn.Conv2d(128, 128, kernel_size=4, padding='same')
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, padding='same')
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU()

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, embedding_dim)
        self.bn_fc = nn.BatchNorm1d(embedding_dim)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.relu4(self.bn4(self.conv4(x)))
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.bn_fc(x)
        x = torch.nn.functional.normalize(x, p=2, dim=1)
        return x


class SiameseNetwork(nn.Module):
    """Siamese network with euclidean distance"""
    def __init__(self, embedding_dim=128):
        super(SiameseNetwork, self).__init__()
        self.backbone = BackboneEncoder(embedding_dim)

    def forward(self, img1, img2):
        embedding1 = self.backbone(img1)
        embedding2 = self.backbone(img2)
        dist = torch.sqrt(torch.sum((embedding1 - embedding2) ** 2, dim=1, keepdim=True) + 1e-6)
        return dist

    def get_embedding(self, img):
        return self.backbone(img)


class CosineSiameseNetwork(nn.Module):
    """Siamese network with cosine similarity"""
    def __init__(self, embedding_dim=128):
        super(CosineSiameseNetwork, self).__init__()
        self.backbone = BackboneEncoder(embedding_dim)

    def forward(self, img1, img2):
        embedding1 = self.backbone(img1)
        embedding2 = self.backbone(img2)
        # Cosine similarity scaled to [0, 1]
        similarity = torch.sum(embedding1 * embedding2, dim=1, keepdim=True)
        similarity = (similarity + 1.0) / 2.0
        return similarity

    def get_embedding(self, img):
        return self.backbone(img)


class ArcFaceNetwork(nn.Module):
    """ArcFace network for face recognition"""
    def __init__(self, embedding_dim=128, num_classes=202):
        super(ArcFaceNetwork, self).__init__()
        self.backbone = BackboneEncoder(embedding_dim)
        self.arcface_head = ArcFaceLoss(num_classes, embedding_dim, s=64.0, m=0.50)

    def forward(self, img, labels=None):
        embeddings = self.backbone(img)
        if labels is not None:
            return self.arcface_head(embeddings, labels)
        return embeddings


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================
def load_checkpoint(checkpoint_path, model, optimizer, device):
    """Load checkpoint and return starting epoch and best loss (handles both old and new formats)"""
    if not os.path.exists(checkpoint_path):
        return 0, float('inf')
    
    try:
        print(f"📂 Found checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Handle new format (with metadata)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_loss = checkpoint.get('best_loss', float('inf'))
            print(f"✓ Resumed from epoch {start_epoch}, Best loss: {best_loss:.6f}")
            return start_epoch, best_loss
        
        # Handle old format (just state dict)
        else:
            print(f"⚠️  Old checkpoint format detected, loading weights only (starting from epoch 1)")
            model.load_state_dict(checkpoint)
            return 0, float('inf')
    
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        print(f"⚠️  Starting training from scratch")
        return 0, float('inf')


def save_checkpoint(checkpoint_path, model, optimizer, epoch, loss):
    """Save checkpoint with model, optimizer state, epoch and loss"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_loss': loss,
        'timestamp': datetime.now().isoformat()
    }, checkpoint_path)


def load_training_history(history_path):
    """Load previous training history if it exists"""
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                return json.load(f)
        except:
            return {
                'train_loss': [],
                'val_loss': [],
                'loss_history': [],
                'val_loss_history': []
            }
    return {
        'train_loss': [],
        'val_loss': [],
        'loss_history': [],
        'val_loss_history': []
    }


def save_training_history(history_path, history):
    """Save training history"""
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)


# ============================================================
# TRAINING FUNCTIONS
# ============================================================
def train_epoch(model, train_loader, criterion, optimizer, device, model_type='euclidean'):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc="Training")
    
    for batch_idx, batch in enumerate(progress_bar):
        if model_type == 'arcface':
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            
            output = model(images, labels)
            loss = output if isinstance(output, torch.Tensor) and output.dim() == 0 else criterion(model.backbone(images), labels)
        else:
            img1, img2, labels = batch
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            outputs = model(img1, img2)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': total_loss / (batch_idx + 1)})

    return total_loss / len(train_loader)


def validate(model, val_loader, criterion, device, model_type='euclidean'):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validating")):
            if model_type == 'arcface':
                images, labels = batch
                images = images.to(device)
                labels = labels.to(device)
                
                output = model(images, labels)
                loss = output if isinstance(output, torch.Tensor) and output.dim() == 0 else criterion(model.backbone(images), labels)
            else:
                img1, img2, labels = batch
                img1 = img1.to(device)
                img2 = img2.to(device)
                labels = labels.to(device)

                outputs = model(img1, img2)
                loss = criterion(outputs, labels)

            total_loss += loss.item()

    return total_loss / len(val_loader)


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================
print("\n" + "="*70 + "\nBUILDING AND COMPILING MODELS\n" + "="*70)

# Initialize data generator
data_generator = BiometricDataGenerator(POSITIVE_DIR, NEGATIVE_DIR, image_size, validation_split, augmentation_enabled)

# Load image paths (NOT images)
if not data_generator.load_image_paths():
    print("❌ No positive images found. Please add images to:", POSITIVE_DIR)
    exit(1)

data_generator.load_negative_paths(limit=500)

print(f"\n✓ Data paths loaded successfully!")
print(f"  Positive images: {len(data_generator.positive_paths)}")
print(f"  Negative images: {len(data_generator.negative_paths)}")
print(f"  People classes: {len(set(data_generator.positive_labels))}")

# Split data for ArcFace
num_train = int(len(data_generator.positive_paths) * (1 - validation_split))
train_arcface_paths = data_generator.positive_paths[:num_train]
train_arcface_labels = data_generator.positive_labels[:num_train]
val_arcface_paths = data_generator.positive_paths[num_train:]
val_arcface_labels = data_generator.positive_labels[num_train:]

print(f"\n✓ Data split created!")
print(f"  ArcFace Train: {len(train_arcface_paths)} images")
print(f"  ArcFace Val: {len(val_arcface_paths)} images")

# Create dataloaders with on-the-fly pair generation
print("\n📂 Creating data loaders with on-the-fly pair generation...")

# For pairwise networks: Generate pairs on-the-fly (10k per epoch)
train_pairwise_dataset = OnTheFlyPairwiseDataset(
    data_generator.positive_paths,
    data_generator.positive_labels,
    data_generator.negative_paths,
    image_size,
    data_generator.augmentor,
    num_samples=10000
)

val_pairwise_dataset = OnTheFlyPairwiseDataset(
    val_arcface_paths,
    val_arcface_labels,
    data_generator.negative_paths,
    image_size,
    data_generator.augmentor,
    num_samples=2000
)

# For ArcFace: Regular lazy loading
train_arcface_dataset = ArcFaceDataset(train_arcface_paths, train_arcface_labels, image_size, data_generator.augmentor)
val_arcface_dataset = ArcFaceDataset(val_arcface_paths, val_arcface_labels, image_size, data_generator.augmentor)

train_pairwise_loader = DataLoader(train_pairwise_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_pairwise_loader = DataLoader(val_pairwise_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
train_arcface_loader = DataLoader(train_arcface_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_arcface_loader = DataLoader(val_arcface_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print("✓ Data loaders ready!")

# Initialize models
num_classes = len(set(data_generator.positive_labels))
euclidean_model = SiameseNetwork(embedding_dim).to(DEVICE)
cosine_model = CosineSiameseNetwork(embedding_dim).to(DEVICE)
arcface_model = ArcFaceNetwork(embedding_dim, num_classes).to(DEVICE)

# Loss functions
contrastive_criterion = ContrastiveLoss(margin=1.0)
cosine_criterion = CosineSiameseLoss()
arcface_criterion = ArcFaceLoss(num_classes, embedding_dim)

# Optimizers
euclidean_optimizer = optim.Adam(euclidean_model.parameters(), lr=learning_rate)
cosine_optimizer = optim.Adam(cosine_model.parameters(), lr=learning_rate)
arcface_optimizer = optim.Adam(arcface_model.parameters(), lr=learning_rate)

# Learning rate schedulers
euclidean_scheduler = optim.lr_scheduler.StepLR(euclidean_optimizer, step_size=5, gamma=0.5)
cosine_scheduler = optim.lr_scheduler.StepLR(cosine_optimizer, step_size=5, gamma=0.5)
arcface_scheduler = optim.lr_scheduler.StepLR(arcface_optimizer, step_size=5, gamma=0.5)

# Training configurations
training_configs = {
    "euclidean_siamese": {
        "model": euclidean_model,
        "train_loader": train_pairwise_loader,
        "val_loader": val_pairwise_loader,
        "criterion": contrastive_criterion,
        "optimizer": euclidean_optimizer,
        "scheduler": euclidean_scheduler,
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "euclidean_model_best.pt"),
        "history_path": os.path.join(RESULTS_DIR, "euclidean_history.json"),
        "model_type": "euclidean"
    },
    "cosine_siamese": {
        "model": cosine_model,
        "train_loader": train_pairwise_loader,
        "val_loader": val_pairwise_loader,
        "criterion": cosine_criterion,
        "optimizer": cosine_optimizer,
        "scheduler": cosine_scheduler,
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "cosine_model_best.pt"),
        "history_path": os.path.join(RESULTS_DIR, "cosine_history.json"),
        "model_type": "cosine"
    },
    "arcface_siamese": {
        "model": arcface_model,
        "train_loader": train_arcface_loader,
        "val_loader": val_arcface_loader,
        "criterion": arcface_criterion,
        "optimizer": arcface_optimizer,
        "scheduler": arcface_scheduler,
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "arcface_model_best.pt"),
        "history_path": os.path.join(RESULTS_DIR, "arcface_history.json"),
        "model_type": "arcface"
    }
}

performance_metrics = {}

# ============================================================
# TRAINING LOOP
# ============================================================
for model_name, config in training_configs.items():
    print(f"\n🚀 Training configuration: {model_name.upper()}")
    print("="*70)
    
    model = config["model"]
    train_loader = config["train_loader"]
    val_loader = config["val_loader"]
    criterion = config["criterion"]
    optimizer = config["optimizer"]
    scheduler = config["scheduler"]
    checkpoint_path = config["checkpoint_path"]
    history_path = config["history_path"]
    model_type = config["model_type"]

    # Load previous checkpoint if exists
    start_epoch, best_val_loss = load_checkpoint(checkpoint_path, model, optimizer, DEVICE)
    
    # Load previous history if exists
    history = load_training_history(history_path)
    if history['loss_history']:
        print(f"📊 Loaded {len(history['loss_history'])} previous epochs")

    patience_counter = 0
    patience = 10
    training_start_time = time.time()

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE, model_type)
        val_loss = validate(model, val_loader, criterion, DEVICE, model_type)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['loss_history'].append(train_loss)
        history['val_loss_history'].append(val_loss)

        print(f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(checkpoint_path, model, optimizer, epoch, best_val_loss)
            save_training_history(history_path, history)
            print(f"✓ Model saved! (Best val loss: {best_val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⚠️  Early stopping triggered!")
                break

        scheduler.step()
        
        # Save history every epoch
        save_training_history(history_path, history)

    elapsed_time = time.time() - training_start_time

    # Save metrics
    performance_metrics[model_name] = {
        "training_time_seconds": elapsed_time,
        "final_loss": float(history['train_loss'][-1]),
        "final_val_loss": float(history['val_loss'][-1]),
        "loss_history": history['loss_history'],
        "val_loss_history": history['val_loss_history'],
        "best_val_loss": float(best_val_loss),
        "epochs_trained": len(history['loss_history'])
    }

    print(f"\n✓ Training completed in {elapsed_time:.2f} seconds")
    print(f"  Epochs trained: {len(history['loss_history'])}")
    print(f"  Final Training Loss: {history['train_loss'][-1]:.6f}")
    print(f"  Final Validation Loss: {history['val_loss'][-1]:.6f}")

# ============================================================
# SAVE MODELS
# ============================================================
print("\n" + "="*70)
print("SAVING MODELS")
print("="*70)

# Save embeddings
embedding_model_euclidean = euclidean_model.backbone
embedding_model_path_euclidean = os.path.join(MODELS_DIR, "embedding_backbone_euclidean.pt")
torch.save(embedding_model_euclidean.state_dict(), embedding_model_path_euclidean)
print(f"✓ Embedding Backbone (Euclidean) saved: {embedding_model_path_euclidean}")

embedding_model_cosine = cosine_model.backbone
embedding_model_path_cosine = os.path.join(MODELS_DIR, "embedding_backbone_cosine.pt")
torch.save(embedding_model_cosine.state_dict(), embedding_model_path_cosine)
print(f"✓ Embedding Backbone (Cosine) saved: {embedding_model_path_cosine}")

embedding_model_arcface = arcface_model.backbone
embedding_model_path_arcface = os.path.join(MODELS_DIR, "embedding_backbone_arcface.pt")
torch.save(embedding_model_arcface.state_dict(), embedding_model_path_arcface)
print(f"✓ Embedding Backbone (ArcFace) saved: {embedding_model_path_arcface}")

# Save full models
cosine_model_path = os.path.join(MODELS_DIR, "cosine_siamese_model.pt")
torch.save(cosine_model.state_dict(), cosine_model_path)
print(f"✓ Cosine Siamese Model saved: {cosine_model_path}")

arcface_model_path = os.path.join(MODELS_DIR, "arcface_model.pt")
torch.save(arcface_model.state_dict(), arcface_model_path)
print(f"✓ ArcFace Model saved: {arcface_model_path}")

euclidean_model_path = os.path.join(MODELS_DIR, "euclidean_siamese_model.pt")
torch.save(euclidean_model.state_dict(), euclidean_model_path)
print(f"✓ Euclidean Siamese Model saved: {euclidean_model_path}")

# Save config
model_config = {
    "embedding_dim": embedding_dim,
    "num_classes": num_classes,
    "image_size": image_size,
    "models": {
        "embedding_backbone_euclidean": embedding_model_path_euclidean,
        "embedding_backbone_cosine": embedding_model_path_cosine,
        "embedding_backbone_arcface": embedding_model_path_arcface,
        "cosine_siamese": cosine_model_path,
        "arcface": arcface_model_path,
        "euclidean_siamese": euclidean_model_path
    }
}

config_path = os.path.join(MODELS_DIR, "model_config.json")
with open(config_path, "w") as f:
    json.dump(model_config, f, indent=4)
print(f"✓ Model configuration saved: {config_path}")

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

metrics_path = os.path.join(RESULTS_DIR, "training_performance_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(performance_metrics, f, indent=4)
print(f"✓ Metrics saved to: {metrics_path}")

# ============================================================
# PLOTTING
# ============================================================
print("\n📊 Generating plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (model_name, metrics) in enumerate(performance_metrics.items()):
    ax = axes[idx]
    epochs_range = range(1, len(metrics['loss_history']) + 1)
    ax.plot(epochs_range, metrics['loss_history'], label='Training Loss', linewidth=2, marker='o')
    ax.plot(epochs_range, metrics['val_loss_history'], label='Validation Loss', linewidth=2, marker='s')
    ax.set_title(f'{model_name.replace("_", " ").upper()} - Loss', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epochs', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "training_validation_loss.png"), dpi=300, bbox_inches='tight')
print(f"✓ Loss plot saved")
plt.close()

fig, ax = plt.subplots(figsize=(14, 6))
for model_name, metrics in performance_metrics.items():
    ax.plot(metrics['loss_history'], label=f'{model_name} (Train)', linewidth=2)
    ax.plot(metrics['val_loss_history'], label=f'{model_name} (Val)', linewidth=2, linestyle='--')

ax.set_title('All Models - Training vs Validation Loss', fontsize=14, fontweight='bold')
ax.set_xlabel('Epochs', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.legend(fontsize=10, loc='best', ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "model_training_comparison.png"), dpi=300, bbox_inches='tight')
print(f"✓ Comparison plot saved")
plt.close()

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "="*70)
print("TRAINING SUMMARY")
print("="*70)

summary_report = {
    "timestamp": datetime.now().isoformat(),
    "configuration": {
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "embedding_dim": embedding_dim,
        "num_classes": num_classes,
    },
    "training_data": {
        "positive_images": len(data_generator.positive_paths),
        "negative_images": len(data_generator.negative_paths),
        "positive_people": num_classes,
    },
    "models": performance_metrics
}

for model_name, metrics in performance_metrics.items():
    print(f"\nModel: {model_name.upper()}")
    print(f"  Epochs Trained: {metrics['epochs_trained']}")
    print(f"  Training Time: {metrics['training_time_seconds']:.2f}s")
    print(f"  Final Train Loss: {metrics['final_loss']:.6f}")
    print(f"  Final Val Loss: {metrics['final_val_loss']:.6f}")
    print(f"  Best Val Loss: {metrics['best_val_loss']:.6f}")

summary_path = os.path.join(RESULTS_DIR, "training_summary_report.json")
with open(summary_path, "w") as f:
    json.dump(summary_report, f, indent=4)

print("\n" + "="*70)
print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\nModels saved to: {MODELS_DIR}/")
print(f"Results saved to: {RESULTS_DIR}/")
print(f"\n💾 Features:")
print(f"  ✓ On-the-fly pair generation (no pre-computation)")
print(f"  ✓ Lazy image loading (one batch at a time)")
print(f"  ✓ Checkpoint resumption (continue from last epoch)")
print(f"  ✓ Training history persistence")
print(f"  ✓ Backward compatible with old checkpoints")
print(f"  ✓ Efficient for datasets with 20,000+ images")
