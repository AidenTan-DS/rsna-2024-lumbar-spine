# RSNA 2024 Lumbar Spine Degenerative Classification

[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00D4FF)](https://github.com/ultralytics/ultralytics)

A YOLOv8-based object detection approach for classifying lumbar spine degenerative conditions from MRI images.

## 🎯 Problem Statement

Detect and classify three types of degenerative spine conditions across 5 vertebral levels with 3 severity grades:

- **SCS** - Spinal Canal Stenosis
- **SS** - Subarticular Stenosis (Left/Right)
- **NFN** - Neural Foraminal Narrowing (Left/Right)

**Severity Grades**: Normal/Mild, Moderate, Severe  
**Vertebral Levels**: L1/L2, L2/L3, L3/L4, L4/L5, L5/S1  
**Total Classes**: 75 (5 conditions × 5 levels × 3 severities)

## 🏗️ Architecture

### Key Innovation: Detection-based Classification

Instead of traditional image classification, we reformulate the problem as **object detection**:
- Detect bounding boxes around degenerative regions
- Classify both location (vertebral level) and severity simultaneously
- Leverage spatial information for better accuracy

### Dual-Model Strategy

For each condition, we train **two versions**:
1. **Normal Model**: Specialized in detecting Normal/Mild and Moderate cases
2. **Severe Model**: Specialized in detecting Severe cases

During inference, both models are used together for comprehensive prediction.

### Multi-Scale Training & Inference

**Training**: Models trained at two resolutions:
- **384×384**: Faster training, captures global context
- **512×512**: Balanced speed and accuracy

**Inference**: Three image resolutions for robust predictions:
- **384×384**: Fast inference
- **512×512**: Balanced inference
- **768×768**: High precision (uses 512px models)

Final predictions are averaged across all scales.

## 📁 Project Structure

```
rsna-2024-lumbar-spine/
├── data_process/                           # Data preparation notebooks
│   ├── lsdc-gen-yolo-data-384.ipynb       # Generate 384px training data
│   ├── lsdc-gen-yolo-data-384-severe.ipynb # Generate 384px severe data
│   ├── lsdc-gen-yolo-data-512.ipynb       # Generate 512px training data
│   ├── lsdc-gen-yolo-data-512-severe.ipynb # Generate 512px severe data
│   ├── lsdc-gen-yolo-data-768.ipynb       # Generate 768px training data
│   └── lsdc-gen-yolo-data-768-severe.ipynb # Generate 768px severe data
│
├── script_and_yaml/                        # Training scripts and configs
│   ├── augment.py                         # Custom data augmentation
│   ├── train_yolo_scs.py                  # Train SCS normal model
│   ├── train_yolo_scs_severe.py           # Train SCS severe model
│   ├── train_yolo_ss.py                   # Train SS normal model
│   ├── train_yolo_ss_severe.py            # Train SS severe model
│   ├── train_yolo_nfn.py                  # Train NFN normal model
│   ├── train_yolo_nfn_severe.py           # Train NFN severe model
│   └── yolo_*.yaml                        # YAML configs (42 files)
│
├── train.ipynb                             # Master training notebook
├── inference.ipynb                         # Inference pipeline
└── README.md                               # This file
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install ultralytics albumentations pydicom pandas numpy opencv-python tqdm
```

### Step 1: Data Preparation

Generate YOLO-format training data:

```bash
# Run data preparation notebooks in data_process/
# These convert DICOM images and coordinates to YOLO format
jupyter notebook data_process/lsdc-gen-yolo-data-384.ipynb
jupyter notebook data_process/lsdc-gen-yolo-data-384-severe.ipynb
jupyter notebook data_process/lsdc-gen-yolo-data-512.ipynb
jupyter notebook data_process/lsdc-gen-yolo-data-512-severe.ipynb
# ... repeat for other sizes
```

**Output**: Creates `data_fold{0,1}/` directories with images and labels in YOLO format.

### Step 2: Training

Train all models using the provided scripts. Total: **24 models** (3 conditions × 2 versions × 2 folds × 2 sizes)

#### SCS Models (Spinal Canal Stenosis) - 30 epochs

```bash
# 512px models
python script_and_yaml/train_yolo_scs_severe.py yolov8l.pt 0 512 30
python script_and_yaml/train_yolo_scs_severe.py yolov8l.pt 1 512 30
python script_and_yaml/train_yolo_scs.py yolov8l.pt 0 512 30
python script_and_yaml/train_yolo_scs.py yolov8l.pt 1 512 30

# 384px models
python script_and_yaml/train_yolo_scs_severe.py yolov8l.pt 0 384 30
python script_and_yaml/train_yolo_scs_severe.py yolov8l.pt 1 384 30
python script_and_yaml/train_yolo_scs.py yolov8l.pt 0 384 30
python script_and_yaml/train_yolo_scs.py yolov8l.pt 1 384 30
```

#### SS Models (Subarticular Stenosis) - 35 epochs

```bash
# 512px models
python script_and_yaml/train_yolo_ss_severe.py yolov8l.pt 0 512 35
python script_and_yaml/train_yolo_ss_severe.py yolov8l.pt 1 512 35
python script_and_yaml/train_yolo_ss.py yolov8l.pt 0 512 35
python script_and_yaml/train_yolo_ss.py yolov8l.pt 1 512 35

# 384px models
python script_and_yaml/train_yolo_ss_severe.py yolov8l.pt 0 384 35
python script_and_yaml/train_yolo_ss_severe.py yolov8l.pt 1 384 35
python script_and_yaml/train_yolo_ss.py yolov8l.pt 0 384 35
python script_and_yaml/train_yolo_ss.py yolov8l.pt 1 384 35
```

#### NFN Models (Neural Foraminal Narrowing) - 35 epochs

```bash
# 512px models
python script_and_yaml/train_yolo_nfn_severe.py yolov8l.pt 0 512 35
python script_and_yaml/train_yolo_nfn_severe.py yolov8l.pt 1 512 35
python script_and_yaml/train_yolo_nfn.py yolov8l.pt 0 512 35
python script_and_yaml/train_yolo_nfn.py yolov8l.pt 1 512 35

# 384px models
python script_and_yaml/train_yolo_nfn_severe.py yolov8l.pt 0 384 35
python script_and_yaml/train_yolo_nfn_severe.py yolov8l.pt 1 384 35
python script_and_yaml/train_yolo_nfn.py yolov8l.pt 0 384 35
python script_and_yaml/train_yolo_nfn.py yolov8l.pt 1 384 35
```

**Training Arguments**:
- `yolov8l.pt`: Pretrained YOLOv8-Large weights
- `0` or `1`: Fold index for cross-validation
- `384` or `512`: Image size for training
- `30` or `35`: Number of epochs

**Training Time**: ~6-8 hours on GPU for all models

### Step 3: Inference

Run multi-scale inference using the inference notebook:

```bash
jupyter notebook inference.ipynb
```

The pipeline will:
1. Convert test DICOM images to JPG
2. Run inference at 384px, 512px, and 768px
3. Ensemble predictions across scales
4. Generate `submission.csv`

**Inference Script Usage** (manual):
```bash
python infer.py /path/to/models 384 1 pred1.csv
python infer.py /path/to/models 512 1 pred2.csv
python infer.py /path/to/models 768 1 pred3.csv
```

**Arguments**:
- `/path/to/models`: Directory containing trained model weights
- `384/512/768`: Image size for inference
- `1`: Fold index to use (0 or 1)
- `pred1.csv`: Output prediction file

## 🔧 Technical Details

### Data Format Conversion

**Input**: `train_label_coordinates.csv` with coordinates (x, y)  
**Output**: YOLO format txt files

```python
# Coordinate transformation
x_center = x / image_width
y_center = y / image_height

# Fixed bounding box size
width = FIXED_BOX_SIZE / image_width    # 28/384 or 28/512
height = FIXED_BOX_SIZE / image_height

# YOLO format: class_id x_center y_center width height
```

### MRI Modality Mapping

Different MRI sequences are optimal for different conditions:

| Condition | MRI Sequence | Reason |
|-----------|-------------|---------|
| SCS | Sagittal T2/STIR | Best for canal visualization |
| SS | Axial T2 | Best for lateral recess view |
| NFN | Sagittal T1 | Best for foraminal assessment |

### Post-Processing

Smart weighting strategy to improve predictions:

```python
# Severity-based scaling (applied when score > 0.2)
if severity == 'Severe':
    score *= 1.8      # Boost severe detection
elif severity == 'Moderate':
    score *= 1.2      # Boost moderate detection
else:
    score *= 0.8488   # Reduce mild detection

# Normalize to probability distribution
scores = scores / scores.sum()
```

### Study-Level Aggregation

For each study with multiple images:
```python
# Take maximum confidence across all images
final_score = np.max(all_predictions)
```

## 📊 Model Training Details

### Hyperparameters

```yaml
Model: YOLOv8-Large (yolov8l.pt)
Training Sizes: 384, 512
Inference Sizes: 384, 512, 768
Batch Size: 16
Epochs: 
  - SCS: 30
  - SS: 35
  - NFN: 35
Optimizer: AdamW
Learning Rate: 0.001
Confidence Thresholds:
  - SCS: 0.01
  - SS: 0.02
  - NFN: 0.02
```

### Data Augmentation

- Horizontal/Vertical Flip
- Random Rotation (±10-15°)
- Random Translation (±10-15%)
- Random Scaling (±50-60%)
- HSV Color Jittering
- Mosaic Augmentation

### Cross-Validation

2-fold cross-validation strategy:
- **Fold 0**: Train on `fold != 0`, validate on `fold == 0`
- **Fold 1**: Train on `fold != 1`, validate on `fold == 1`

## 🎯 Model Architecture Summary

```
Total Models: 24

Breakdown:
├── SCS (Spinal Canal Stenosis)
│   ├── Normal version: 4 models (fold0/1 × size384/512)
│   └── Severe version: 4 models (fold0/1 × size384/512)
│
├── SS (Subarticular Stenosis)
│   ├── Normal version: 4 models (fold0/1 × size384/512)
│   └── Severe version: 4 models (fold0/1 × size384/512)
│
└── NFN (Neural Foraminal Narrowing)
    ├── Normal version: 4 models (fold0/1 × size384/512)
    └── Severe version: 4 models (fold0/1 × size384/512)

Inference: Uses fold 1 models at 3 scales (384/512/768)
```

## 🔍 File Naming Convention

### YAML Config Files

```
yolo_{condition}_fold{fold}_{size}_{version}.yaml

Examples:
- yolo_scs_fold0_512.yaml          # SCS, Fold 0, 512px, Normal
- yolo_ss_fold1_384_severe.yaml    # SS, Fold 1, 384px, Severe
```

### Model Weights (Output)

```
{condition}_fold{fold}_{size}_{version}.pt

Examples:
- scs_fold0_512_normal.pt
- ss_fold1_384_severe.pt
- nfn_fold0_512_normal.pt
```

## 📝 Usage Notes

### For Kaggle Submission

1. Upload this repository and trained models to Kaggle as datasets
2. Create a new notebook
3. Add the datasets
4. Run `inference.ipynb`
5. Submit the generated `submission.csv`

### For Local Reproduction

1. Download competition data from Kaggle
2. Update paths in notebooks to point to your local data
3. Follow the Quick Start guide above
4. Ensure you have a GPU with at least 16GB memory

## 🛠️ Customization

### Training with Different Settings

```bash
# Use a different model
python script_and_yaml/train_yolo_scs.py yolov8x.pt 0 640 50

# Parameters:
# - yolov8x.pt: YOLOv8-XLarge (larger model)
# - 0: Fold index
# - 640: Image size
# - 50: More epochs
```

### Adjusting Inference Confidence

Edit the `settings` in `infer.py`:

```python
settings = [
    ('Sagittal T2/STIR', scs_models, scs_id2label, scs_label_set, 0.01),  # Lower = more detections
    ('Axial T2', ss_models, ss_id2label, ss_label_set, 0.02),
    ('Sagittal T1', nfn_models, nfn_id2label, nfn_label_set, 0.02)
]
```

### Modifying Severity Scalers

In `infer.py`, adjust the post-processing weights:

```python
if severity == 'Severe':
    scaler = 1.8      # Increase for more severe predictions
elif severity == 'Moderate':
    scaler = 1.2      # Adjust moderate sensitivity
else:
    scaler = 0.8488   # Adjust normal/mild sensitivity
```



## 📚 References

- [RSNA 2024 Competition](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [YOLOv8 Documentation](https://docs.ultralytics.com/)


**Happy Coding!** 🚀

If you find this repository helpful, please consider giving it a ⭐!