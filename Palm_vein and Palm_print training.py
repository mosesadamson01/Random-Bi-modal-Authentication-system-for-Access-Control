"""
Updated biometric training script with:
- ArcFace numerical stability fixes
- Dataset checks & negative-class handling
- WeightedRandomSampler for imbalance
- Pretrained ResNet18 embedding backbone (1-channel)
- AdamW optimizer + CosineAnnealingLR
- Per-epoch validation diagnostics and ROC evaluation
"""

import os
import math
import glob
import random
import itertools
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset, WeightedRandomSampler

import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from sklearn.metrics import roc_curve, auc, confusion_matrix

# ==========================================
# 1. ARC FACE MARGIN LAYER (stable)
# ==========================================
class ArcFace(nn.Module):
    def __init__(self, in_features, out_features, s=64.0, m=0.50, eps=1e-7):
        super(ArcFace, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.eps = eps

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings, labels):
        # Normalize embeddings & weights
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        weight_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(embeddings_norm, weight_norm)

        # Numerical stability: clamp cosine into (-1, 1)
        cosine = cosine.clamp(-1.0 + self.eps, 1.0 - self.eps)

        # Safe computation of sine
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(min=0.0))

        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # one-hot and compose outputs
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.s
        return output

# ==========================================
# 2. ResNet18 embedding backbone (1-channel)
# ==========================================
class ResNetEmbedding(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()
        resnet = models.resnet18(pretrained=pretrained)
        # adapt first conv for 1-channel input
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # keep feature extractor and final pooling
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            resnet.avgpool
        )
        self.fc = nn.Linear(resnet.fc.in_features, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# ==========================================
# 3. DATASET ENGINE (accepts disjoint negative folder)
# ==========================================
class BiometricDataset(Dataset):
    def __init__(self, root_dir, negative_dir, modality, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform

        # Parse person_* folders as positive identities
        person_folders = [f for f in os.listdir(root_dir) if f.startswith("person_")]
        person_folders.sort()

        for idx, folder in enumerate(person_folders):
            modality_path = os.path.join(root_dir, folder, modality)
            if os.path.exists(modality_path):
                imgs = glob.glob(os.path.join(modality_path, "*.jpg"))
                imgs.sort()
                self.image_paths.extend(imgs)
                self.labels.extend([idx] * len(imgs))

        self.num_valid_classes = len(person_folders)

        # Parse separate negative dataset folder
        self.negative_label = None
        if negative_dir and os.path.exists(negative_dir):
            modality_neg_path = os.path.join(negative_dir, modality)
            if os.path.exists(modality_neg_path):
                neg_imgs = glob.glob(os.path.join(modality_neg_path, "*.jpg"))
            else:
                neg_imgs = glob.glob(os.path.join(negative_dir, "*.jpg"))

            if neg_imgs:
                neg_imgs.sort()
                self.image_paths.extend(neg_imgs)
                self.labels.extend([self.num_valid_classes] * len(neg_imgs))
                self.negative_label = self.num_valid_classes
                print(f"[{modality.upper()}] Loaded {len(neg_imgs)} negative samples from: {negative_dir}")

        # Final class counts
        has_negatives = self.negative_label is not None
        self.total_classes = self.num_valid_classes + (1 if has_negatives else 0)

        # stats
        self._num_corrupted = 0

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Safe image loading
        try:
            image = Image.open(img_path).convert('L')
        except Exception as e:
            self._num_corrupted += 1
            if self._num_corrupted % 50 == 0:
                print(f"[Warning] {self._num_corrupted} corrupted images encountered; latest: {img_path}")
            # fallback blank image: PIL size is (width, height) -> we want Resize((171,128)) later
            image = Image.new('L', (128, 171), color=0)

        if self.transform:
            image = self.transform(image)

        return image, label

# ==========================================
# 4. VERIFY ROC / AUC (pairwise sampling)
# ==========================================
def evaluate_verification_roc(model, arcface=None, dataloader=None, device='cpu', negative_label=None, pairs_sample=500):
    model.eval()
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            emb = model(images)
            emb = F.normalize(emb, p=2, dim=1)
            all_embeddings.append(emb.cpu().numpy())
            all_labels.append(labels.numpy())

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    n = len(all_labels)
    if n < 2:
        return None, None, 0.0

    # sample indices
    num_samples = min(n, pairs_sample)
    indices = np.random.choice(n, num_samples, replace=False)

    similarities = []
    ground_truth_matches = []

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            idx1, idx2 = indices[i], indices[j]
            sim = float(np.dot(all_embeddings[idx1], all_embeddings[idx2]))
            similarities.append(sim)

            lbl1, lbl2 = int(all_labels[idx1]), int(all_labels[idx2])
            # matches considered only if both are same positive identity (not negatives)
            if lbl1 == lbl2 and (negative_label is None or lbl1 != negative_label):
                ground_truth_matches.append(1)
            else:
                ground_truth_matches.append(0)

    if len(set(ground_truth_matches)) < 2:
        return None, None, 0.0

    fpr, tpr, _ = roc_curve(ground_truth_matches, similarities)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc

# ==========================================
# Helper to filter Subset (remove negative samples)
# ==========================================
def filter_subset_remove_label(subset, label_to_remove):
    if label_to_remove is None:
        return subset
    dataset = subset.dataset
    new_indices = [idx for idx in subset.indices if dataset.labels[idx] != label_to_remove]
    return Subset(dataset, new_indices)

# ==========================================
# 5. TRAINING ENGINE
# ==========================================
def train_model(modality,
                positive_dir,
                negative_dir,
                epochs=30,
                batch_size=32,
                lr=3e-4,
                embedding_dim=128,
                use_pretrained_backbone=True,
                balance_with_sampler=True,
                device=None):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"\n==========================================\nTRAINING MODALITY: {modality.upper()} on {device}\n==========================================")

    transform = transforms.Compose([
        transforms.Resize((171, 128)),  # (H, W)
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    full_dataset = BiometricDataset(positive_dir, negative_dir, modality, transform)
    print("Detected classes:", full_dataset.num_valid_classes, "negatives:", full_dataset.negative_label is not None)
    print("Total samples:", len(full_dataset))

    # dataset class counts
    counts = Counter(full_dataset.labels)
    print("Sample counts per label (label:count) =>", dict(counts))

    # split dataset
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # For closed-set classification training with ArcFace exclude negatives:
    classification_train_subset = filter_subset_remove_label(train_dataset, full_dataset.negative_label)
    if len(classification_train_subset) == 0:
        raise ValueError("No positive samples left for closed-set classification after excluding negatives. Check dataset.")

    print("Training samples (closed-set):", len(classification_train_subset))
    print("Validation samples (for verification & closed-set eval):", len(val_dataset))

    # Create embedding model
    model = ResNetEmbedding(embedding_dim=embedding_dim, pretrained=use_pretrained_backbone).to(device)

    # ArcFace should be sized to number of positive identities only (exclude negatives from closed-set)
    arcface_out_features = full_dataset.num_valid_classes
    arcface = ArcFace(in_features=embedding_dim, out_features=arcface_out_features, s=64.0, m=0.5).to(device)

    # Sampler for imbalance (compute on classification_train_subset)
    train_indices = classification_train_subset.indices
    train_labels_for_sampling = [full_dataset.labels[i] for i in train_indices]
    train_label_counts = Counter(train_labels_for_sampling)
    class_weights = {c: 1.0 / (train_label_counts[c]) for c in train_label_counts}
    sample_weights = [class_weights[full_dataset.labels[i]] for i in train_indices]

    if balance_with_sampler:
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(classification_train_subset, batch_size=batch_size, sampler=sampler, num_workers=4)
    else:
        train_loader = DataLoader(classification_train_subset, batch_size=batch_size, shuffle=True, num_workers=4)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(list(model.parameters()) + list(arcface.parameters()), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history_loss = []
    history_acc = []
    history_val_auc = []

    for epoch in range(epochs):
        model.train()
        arcface.train()
        total_loss = 0.0
        total = 0
        correct = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            embeddings = model(images)
            outputs = arcface(embeddings, labels)  # labels are in [0..num_valid_classes-1]
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs.detach(), 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        epoch_loss = total_loss / max(total, 1)
        epoch_acc = 100.0 * correct / max(total, 1)
        history_loss.append(epoch_loss)
        history_acc.append(epoch_acc)
        scheduler.step()

        # Validation: closed-set accuracy (exclude negatives for closed-set measure)
        model.eval()
        arcface.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                # For closed-set evaluation, skip negatives when computing classification accuracy
                mask_pos = (labels != full_dataset.negative_label) if full_dataset.negative_label is not None else torch.ones_like(labels, dtype=torch.bool)
                if mask_pos.sum() > 0:
                    imgs_pos = images[mask_pos]
                    lbls_pos = labels[mask_pos]
                    emb = model(imgs_pos)
                    outputs = arcface(emb, lbls_pos)
                    preds = outputs.argmax(dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(lbls_pos.cpu().numpy())

        # compute confusion matrix & per-class acc
        val_cm = None
        per_class_acc = None
        if len(all_targets) > 0:
            cm = confusion_matrix(all_targets, all_preds, labels=list(range(full_dataset.num_valid_classes)))
            per_class_acc = (cm.diagonal() / (cm.sum(axis=1) + 1e-9))
            val_cm = cm
            print(f"Epoch {epoch+1}/{epochs} -> Loss: {epoch_loss:.4f} | Closed-set Acc: {epoch_acc:.2f}% | Val per-class mean: {100.0 * per_class_acc.mean():.2f}%")
        else:
            print(f"Epoch {epoch+1}/{epochs} -> Loss: {epoch_loss:.4f} | Closed-set Acc: {epoch_acc:.2f}% | No positive samples in val for closed-set eval")

        # Compute verification ROC AUC on validation set (includes negatives)
        fpr, tpr, roc_auc = evaluate_verification_roc(model, arcface, val_loader, device, negative_label=full_dataset.negative_label, pairs_sample=600)
        if roc_auc is not None:
            history_val_auc.append(roc_auc)
            print(f"  Verification AUC (val): {roc_auc:.4f}")
        else:
            history_val_auc.append(0.0)
            print("  Verification AUC (val): insufficient positive/negative pairs to compute ROC")

    # Save states
    model_path = f"embedding_{modality}.pth"
    arcface_path = f"arcface_{modality}.pth"
    torch.save(model.state_dict(), model_path)
    torch.save(arcface.state_dict(), arcface_path)
    print(f"Saved embedding model to {model_path} and arcface to {arcface_path}")

    # Plot diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(range(1, epochs + 1), history_loss, label='Loss', color='#d9534f', linewidth=2)
    axes[0].set_title(f'{modality.upper()} - Loss')
    axes[0].set_xlabel('Epochs')
    axes[0].grid(True)

    axes[1].plot(range(1, epochs + 1), history_acc, label='Closed-set Acc (%)', color='#0275d8', linewidth=2)
    axes[1].set_title(f'{modality.upper()} - Closed-set Accuracy')
    axes[1].set_xlabel('Epochs')
    axes[1].grid(True)

    axes[2].plot(range(1, epochs + 1), history_val_auc, label='Verification AUC', color='#5cb85c', linewidth=2.5)
    axes[2].set_title(f'{modality.upper()} - Verification AUC (val)')
    axes[2].set_xlabel('Epochs')
    axes[2].grid(True)

    plt.tight_layout()
    plot_filename = f"diagnostics_{modality}.png"
    plt.savefig(plot_filename, dpi=150)
    plt.close()
    print(f"Diagnostics saved to {plot_filename}")

# ==========================================
# EXECUTION CONFIGURATION
# ==========================================
if __name__ == "__main__":
    POSITIVE_DATA_DIR = "biometric_dataset"  # update to your path
    NEGATIVE_DATA_DIR = "neg"                 # update to your path (may contain modality subfolders)

    # Train Palmprint Pipeline
    train_model(modality="palmprint",
                positive_dir=POSITIVE_DATA_DIR,
                negative_dir=NEGATIVE_DATA_DIR,
                epochs=50,
                batch_size=32,
                lr=3e-4,
                embedding_dim=128,
                use_pretrained_backbone=True)

    # Train Palmvein Pipeline
    train_model(modality="palmvein",
                positive_dir=POSITIVE_DATA_DIR,
                negative_dir=NEGATIVE_DATA_DIR,
                epochs=50,
                batch_size=32,
                lr=3e-4,
                embedding_dim=128,
                use_pretrained_backbone=True)

