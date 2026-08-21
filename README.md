# Random-Bi-modal-Authentication-system-for-Access-Control


A comprehensive, production-ready biometric authentication platform supporting Face, Fingerprint, Palm Print, and Palm Vein recognition with multi-modal fusion capabilities.

---

##  Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Performance Highlights](#performance-highlights)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

##  Overview

This project implements a **secure, multi-modal biometric authentication system** that combines multiple biometric modalities to achieve near-perfect verification accuracy. Built with Python, PyTorch, TensorFlow, and Tkinter, it provides a complete solution for identity verification in enterprise environments.

### Why Multi-Modal Biometrics?

| Modality               | Accuracy | Strengths                                 | Weaknesses                    |
|------------------------|----------|-------------------------------------------|-------------------------------|
| **Fingerprint**        | 99.90%   | Highly accurate, fast, proven             | Contact-based, can be spoofed |
| **Face (PyTorch)**     | 97.14%   | Contactless, convenient                   | Lighting dependent            |
| **Palm Print**         | 96.23%   | Unique patterns, stable                   | Requires camera setup         |
| **Palm Vein**          | 95.47%   | Anti-spoofing (internal)                  | Requires IR camera            |
| **Multi-Modal Fusion** | 100.00%  | Combines strengths, eliminates weaknesses | More complex implementation   |


## Key Features

### Authentication
- **Multi-Modal Verification**: Supports 4 biometric modalities (Face, Fingerprint, Palm Print, Palm Vein)
- **Smart Fusion**: Weighted-score fusion with optimal weights determined by grid search
- **Random Bi-Modal Selection**: Randomly selects 2 of 4 modalities per session to prevent spoofing
- **Three-Trial Mechanism**: Re-randomizes verification methods after failed attempts
- **Intruder Detection**: Automatically captures and logs intruder images on failed attempts

### Performance & Analytics
- **Real-time Performance Metrics**: AUC, EER, FAR, FRR, TAR displayed live
- **Visual Reports**: Confusion matrices, ROC curves, and DET plots
- **Threshold Calibration**: Automated EER-based threshold optimization
- **Exportable Reports**: Generate DOCX and CSV reports for audit purposes

### User Management
- **Admin Dashboard**: Complete system control with biometric authentication
- **User Enrollment**: Multi-modality enrollment with quality checks
- **Student Management**: Class-based attendance tracking
- **Activity Manager**: User activity tracking and authorization

### Enterprise Features
- **Attendance System**: Mark attendance using any biometric modality
- **Class Management**: Create classes and assign students
- **Database Integration**: SQLite database with full CRUD operations
- **System Logs**: Complete audit trail of all system actions
- **Intruder Gallery**: View and manage intruder capture logs

## System Architecture

┌─────────────────────────────────────────────────────────────────┐
│                    Tkinter GUI Application                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐             │
│  │  Face   │  │  Palm   │  │  Palm   │  │ Finger- │             │
│  │  Model  │  │  Print  │  │  Vein   │  │  print  │             │
│  │         │  │  Model  │  │  Model  │  │  Sensor │             │
│  │ PyTorch │  │ PyTorch │  │ PyTorch │  │ Adafruit│             │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘             │
│       │            │            │            │                  │
│       └────────────┴────────────┴────────────┘                  │
│                            │                                    │
│                    ┌───────▼───────┐                            │
│                    │  Fusion       │                            │
│                    │  Engine       │                            │
│                    │ (Weighted     │                            │
│                    │  Sum)         │                            │
│                    └───────┬───────┘                            │
│                            │                                    │
│                    ┌───────▼───────┐                            │
│                    │  Decision     │                            │
│                    │  Threshold    │                            │
│                    │  (EER-based)  │                            │
│                    └───────────────┘                            │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    Database & Storage Layer                     │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐             │
│  │ SQLite  │  │ Images  │  │ Models  │  │ Logs    │             │
│  │ Users   │  │ Dataset │  │ Check-  │  │ Events  │             │
│  │ Classes │  │ Storage │  │ points  │  │ Intruder│             │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘             │
└─────────────────────────────────────────────────────────────────┘

## Performance Highlights

Based on comprehensive evaluation on a dataset of 200+ users with 30,000+ images:

|         Model / Team         |Accuracy|  AUC   |  EER  |  FAR  |  FRR  |
|------------------------------|--------|--==----|-------|-------|-------|
| PyTorch Face + Fingerprint   |100.00% | 1.0000 | 0.00% | 0.00% | 0.00% |
| PyTorch Face + Palm Print    | 99.38% | 0.9994 | 0.62% | 0.62% | 0.62% |
| PyTorch Face + Palm Vein     | 99.38% | 0.9992 | 0.62% | 0.62% | 0.62% |
| Fingerprint (Standalone)     | 99.90% | 0.9995 | 0.05% | 0.11% | 0.00% |
| PyTorch Face (Standalone)    | 97.14% | 0.9976 | 2.88% | 2.86% | 2.89% |
| Palm Print (Standalone)      | 96.23% | 0.9941 | 3.81% | 3.77% | 3.85% |
| Palm Vein (Standalone)       | 95.47% | 0.9913 | 4.53% | 4.53% | 4.54% |
| TensorFlow Face (Standalone) | 95.09% | 0.9909 | 5.01% | 4.91% | 5.11% |
| TensorFlow + PyTorch Face    | 97.39% | 0.9971 | 2.61% | 2.61% | 2.61% |

Multi-modal fusion with Fingerprint achieves 100% accuracy because no model was trained, instead, each fingerprint was converted to an array of binary numbers. For contactless applications, **Face + Palm** fusions achieve <1% EER.

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU(optional, for faster inference)
- Web-Cam for face and NIR camera for palm capture
- Fingerprint Sensor (AS608 with Adafruit library)



| File                           |            Description                    |
|--------------------------------|-------------------------------------------|
|  embedding_backbone_arcface.pt | PyTorch Face backbone (128-dim embedding) |
|  arcface_palmprint_model.pth   | Palm Print embedding model                |
|    arcface_palmvein_model.pth  | Palm Vein embedding model                 |

### Step 5: Run the Application

```bash
python App.py
```

## Usage

### First-Time Setup

1. **Default Admin Password:** `admin123`
2. **Biometric Enrollment:** Enroll admin biometrics when prompted
3. **User Enrollment:** Add users with their biometric data
4. **Threshold Calibration:** Auto-calibrate thresholds from enrolled users

### Authentication Workflow

1. Start Verification.
2. System randomly selects 2 biometric modalities.
3. User provides the requested biometrics.
4. System verifies and grants/denies access.
5. On failure: 3 attempts, then re-randomizes modalities.
6. On 3 randomization failures: Intruder alert.


## Project Structure

```
biometric-authentication-system/
│
├── App.py                              # Main Tkinter GUI Application
├── data_collection.py                  # Dataset collection script
├── Multimodal_Evaluation_Report.docx   # Full evaluation report
│
├── models/                             # Model definitions
│   ├── each_model.py                   # Individual model evaluation
│   ├── evauate_team.py                 # Team fusion evaluation
│   └── test_*.py                       # Unit tests for each modality
│
├── biometric_dataset/                  # Dataset storage
│   └── person_XXX/
│       ├── face/                       # Face images
│       ├── palmprint/                  # Palm print images
│       ├── palmvein/                   # Palm vein images
│       └── fingerprint/                # Fingerprint .npy templates
│
├── evaluation_results/                 # Evaluation outputs
│   ├── single_modal/                   # Per-modality results
│   └── team_fusion_results/            # Multi-modal fusion results
│
├── reports/                            # Generated reports
├── intruders/                          # Intruder capture images
├── hub.db                              # SQLite database
├── thresholds.json                     # Calibrated thresholds
│
└── requirements.txt                    # Python dependencies
```

## Technical Details

### Model Architectures

#### Face Recognition (PyTorch)
```python
class BackboneEncoder(nn.Module):
    # 4 convolutional layers → Adaptive Avg Pool → 128-dim embedding
    # Input: 224x224 RGB → Output: 128-dim normalized vector
```

#### Palm Print & Palm Vein (Multi-Scale Network)
```python
class MultiScalePalmPrintNet(nn.Module):
    # Dual-branch architecture:
    # - Structure branch (3x3 kernels)
    # - Texture branch (7x5 kernels)
    # - Fusion → 256-dim → 128-dim embedding
```

#### Fingerprint
- **Sensor:** AS608 (Adafruit) via UART
- **Template Extraction:** 512-byte template → normalized float32 vector
- **Storage:** `.npy` files with L2-normalized embeddings

### Evaluation Metrics

|Metric|                Description                 |  Ideal Value  |
|------|--------------------------------------------|---------------|
| AUC  | Ability to distinguish genuine vs impostor | 1.0           |
| EER  | Equal Error Rate (FAR = FRR)               | 0.0           |
| FAR  | False Acceptance Rate (Security)           | 0.0           |
| FRR  | False Rejection Rate (Convenience)         | 0.0           |
| TAR  | True Acceptance Rate (1 - FRR)             | 1.0           |

### Fusion Strategy

The system uses "weighted-score fusion" with optimal weights determined by grid search:

```python
fused_score = wA * scoreA + wB * scoreB
# where wA + wB = 1.0, optimized to minimize EER
```

**Example Optimizations:**
- PyTorch Face + Fingerprint: `w=0.00, 1.00` (Fingerprint dominates)
- Face + Palm Vein: `w=0.04, 0.96` (Palm Vein dominates)
- Face + Palm Print: `w=0.03, 0.97` (Palm Print dominates)


### Development Guidelines

- **Code Style:** PEP 8
- **Testing:** Add unit tests for new features
- **Documentation:** Update README and docstrings
- **Models:** Save checkpoints in `.pth` or `.pt` format

**Note:** Datasets used are not published to keep save the privacy of the volunteers.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Moses Miracle Adamson**
- Email: mosesadamson.01@gmail.com
- GitHub: [github.com/mosesadamson01](https://github.com/mosesadamson01)
- LinkedIn: [linkedin.com/in/mosesadamson](https://linkedin.com/in/mosesadamson)

## Support

If you find this project helpful, please give it a star ⭐ and share it with others!


**Built by Moses Miracle Adamson | Federal University Oye-Ekiti, Nigeria**
