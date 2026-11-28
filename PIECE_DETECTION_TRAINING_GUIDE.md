# 🎓 Chess Piece Detection - Training Guide

## 🎯 Overview

Train a machine learning model to recognize all 12 piece types:
- ♙ White Pawn, ♖ Rook, ♘ Knight, ♗ Bishop, ♕ Queen, ♔ King
- ♟ Black Pawn, ♜ Rook, ♞ Knight, ♝ Bishop, ♛ Queen, ♚ King

---

## 📊 Training Approach Options

### **Option A: Traditional ML (Recommended for Beginners)**
✅ Faster training (minutes)
✅ Works on CPU
✅ Smaller dataset needed (~50-100 images per piece)
✅ Good accuracy (85-95%)

**Method:** HOG + SVM or Random Forest

### **Option B: Deep Learning (Best Accuracy)**
✅ Highest accuracy (95-99%)
✅ More robust to lighting/angle variations
❌ Needs GPU (or slow on CPU)
❌ Larger dataset needed (200-500 images per piece)
❌ Longer training time (hours)

**Method:** CNN or Transfer Learning (MobileNet, ResNet)

### **Option C: Hybrid (Recommended for This Project)**
✅ Best balance of speed and accuracy
✅ Works with current camera setup
✅ Moderate dataset (100-200 images per piece)

**Method:** Transfer Learning with MobileNetV2

---

## 🚀 STEP-BY-STEP TRAINING PROCESS

---

## PHASE 1: Data Collection

### **1.1 Capture Training Images**

You need images of each piece on the board from your camera.

**Run the data collection tool:**
```bash
python collect_piece_data.py
```

**What it does:**
- Shows live camera feed
- Click on a square with a piece
- Saves that square's image
- Label it (wp, wn, wb, wr, wq, wk, bp, bn, bb, br, bq, bk)

**How many images needed:**

| Method | Images per Piece | Total Images |
|--------|------------------|--------------|
| Traditional ML | 50-100 | 600-1200 |
| Deep Learning | 200-500 | 2400-6000 |
| Transfer Learning | 100-200 | 1200-2400 |

**Tips for good data:**
✅ Different board positions
✅ Slight lighting variations
✅ All squares (a1-h8)
✅ Pieces centered and off-center
✅ Some with shadows

### **1.2 Organize Your Dataset**

Create folder structure:
```
piece_dataset/
├── train/
│   ├── wp/  (white pawn)
│   ├── wn/  (white knight)
│   ├── wb/  (white bishop)
│   ├── wr/  (white rook)
│   ├── wq/  (white queen)
│   ├── wk/  (white king)
│   ├── bp/  (black pawn)
│   ├── bn/  (black knight)
│   ├── bb/  (black bishop)
│   ├── br/  (black rook)
│   ├── bq/  (black queen)
│   ├── bk/  (black king)
│   └── empty/  (empty squares)
└── val/
    └── (same structure, 20% of data)
```

---

## PHASE 2: Choose Your Training Method

---

## METHOD A: Transfer Learning (RECOMMENDED)

### **Install Requirements**
```bash
pip install tensorflow pillow scikit-learn matplotlib
```

### **Why Transfer Learning?**
- Pre-trained on ImageNet (1M+ images)
- Learns chess pieces quickly (1-2 hours)
- Works on CPU (but GPU faster)
- High accuracy with less data

### **Training Script Structure**

**Key Steps:**
1. Load MobileNetV2 (pre-trained, freeze base layers)
2. Add custom head for 13 classes (12 pieces + empty)
3. Train only the head (fast!)
4. Fine-tune top layers (optional)
5. Save model

**Expected Results:**
- Training time: 1-2 hours (CPU), 15-30 min (GPU)
- Accuracy: 95-98%
- Model size: ~15 MB

---

## METHOD B: Traditional ML (HOG + SVM)

### **Install Requirements**
```bash
pip install scikit-learn scikit-image joblib
```

### **How It Works:**
1. Extract HOG (Histogram of Oriented Gradients) features
2. Train SVM classifier
3. Very fast inference
4. No GPU needed

**Key Steps:**
1. Load all images
2. Extract HOG features (captures shape/edges)
3. Train Linear SVM
4. Save model (small file ~1-5 MB)

**Expected Results:**
- Training time: 5-15 minutes
- Accuracy: 85-92%
- Very fast inference (<1ms per piece)
- Sensitive to lighting changes

---

## METHOD C: Custom CNN (Advanced)

### **Install Requirements**
```bash
pip install tensorflow keras pillow
```

### **Architecture:**
```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → 
Conv2D(128) → GlobalAvgPool → Dense(256) → Dense(13)
```

**Expected Results:**
- Training time: 2-4 hours
- Accuracy: 93-97%
- Needs more data than transfer learning

---

## PHASE 3: Training Workflow

### **Step 1: Prepare Data**
```python
# Split into train (80%) and validation (20%)
# Apply data augmentation:
#   - Slight rotations (±5°)
#   - Brightness variations
#   - Small shifts
```

### **Step 2: Train Model**
```bash
python train_piece_classifier.py --method mobilenet --epochs 50
```

**Monitor:**
- Training accuracy (should reach 95%+)
- Validation accuracy (should be close to training)
- Loss (should decrease steadily)

**Signs of Good Training:**
✅ Val accuracy within 2-3% of train accuracy
✅ No overfitting (val loss not increasing)
✅ Confusion matrix shows good separation

**Signs of Problems:**
❌ Val accuracy much lower → Overfitting (need more data)
❌ Both accuracies low → Underfitting (train longer/better model)
❌ Some pieces confused → Need more examples of those pieces

### **Step 3: Evaluate Model**
```bash
python evaluate_model.py
```

**Check:**
- Confusion matrix (which pieces get confused?)
- Per-class accuracy
- Real-world test on actual board

**Common Confusions:**
- Queen ↔ King (similar size)
- Bishop ↔ Pawn (similar height)
- Rooks ↔ Pawns (if pieces are similar design)

**Fix:** Collect more examples of confused pairs

### **Step 4: Export Model**
```bash
# Saves to: models/piece_classifier.h5 or piece_classifier.pkl
```

---

## PHASE 4: Integration

### **4.1 Update Detection Code**

Replace simple color detection with:
```python
# Load trained model
model = load_model('models/piece_classifier.h5')

def detect_piece_type(square_img):
    # Preprocess (resize, normalize)
    img = cv2.resize(square_img, (96, 96))
    img = img / 255.0
    
    # Predict
    pred = model.predict(np.expand_dims(img, 0))
    class_idx = np.argmax(pred)
    confidence = np.max(pred)
    
    # Map to piece type
    pieces = ['wp','wn','wb','wr','wq','wk',
              'bp','bn','bb','br','bq','bk','empty']
    return pieces[class_idx], confidence
```

### **4.2 Enhanced FEN Generation**

Now you can build accurate FEN:
```python
def matrix_to_fen(matrix):
    # matrix now contains actual piece types
    # wp → P, wn → N, wb → B, wr → R, wq → Q, wk → K
    # bp → p, bn → n, bb → b, br → r, bq → q, bk → k
    # empty → .
```

### **4.3 Better Move Validation**

Now you can:
- Verify piece type matches legal move
- Detect illegal moves (e.g., pawn moving like knight)
- Handle promotions correctly
- Detect castling automatically

---

## 📈 Performance Benchmarks

### **Inference Speed (per piece)**

| Method | CPU | GPU | Model Size |
|--------|-----|-----|------------|
| HOG + SVM | 0.5ms | N/A | 2 MB |
| MobileNetV2 | 10ms | 2ms | 15 MB |
| Custom CNN | 15ms | 3ms | 25 MB |

**For 32 pieces:**
- HOG + SVM: ~16ms (60 FPS)
- MobileNetV2: ~320ms (3 FPS) on CPU
- MobileNetV2: ~64ms (15 FPS) on GPU

**Recommendation:** For real-time use on CPU → HOG + SVM or optimized MobileNet

---

## 🎯 Quick Start Recipe

### **For Fastest Results (Weekend Project):**

1. **Collect Data (2-3 hours)**
   - Run `collect_piece_data.py`
   - Capture 100 images per piece type
   - Organize into folders

2. **Train Model (1-2 hours)**
   - Use Transfer Learning (MobileNetV2)
   - 30-50 epochs
   - Monitor validation accuracy

3. **Test & Integrate (1 hour)**
   - Evaluate on real board
   - Replace color detection in GUI
   - Test full gameplay

**Total Time:** One weekend (~6-8 hours active work)

---

## 🐛 Troubleshooting Training

### **Problem: Low Accuracy (~60-70%)**
**Causes:**
- Not enough training data
- Poor quality images (blurry, bad angles)
- Too much variation in lighting

**Fix:**
- Collect 50+ more images per class
- Improve camera focus/lighting
- Add data augmentation

### **Problem: Overfitting (Train 95%, Val 70%)**
**Causes:**
- Too few training examples
- Model too complex
- No regularization

**Fix:**
- Collect more data (most important!)
- Add dropout layers
- Use data augmentation
- Reduce model complexity

### **Problem: Specific Pieces Confused**
**Causes:**
- Pieces look similar
- Insufficient examples
- Bad lighting on those pieces

**Fix:**
- Collect 2x more examples of confused pairs
- Check if pieces are distinguishable by eye
- Improve lighting setup

### **Problem: Works in training, fails on real board**
**Causes:**
- Training data doesn't match real usage
- Different lighting at test time
- Different board orientation

**Fix:**
- Capture training data in exact game conditions
- Test data augmentation settings
- Verify camera calibration

---

## 💡 Advanced Tips

### **Data Augmentation for Chess**
```python
# Good augmentations:
✅ Slight rotation (±5°)
✅ Brightness (±15%)
✅ Small shifts (±10%)
✅ Gaussian noise

# Bad augmentations:
❌ Horizontal flip (changes piece orientation)
❌ Large rotations (unrealistic)
❌ Color jitter (pieces are always same color)
```

### **Class Imbalance Handling**
Pawns appear 8x more than queens/kings.

**Solutions:**
- Oversample rare pieces (queen, king)
- Use class weights in training
- Collect equal numbers during data collection

### **Confidence Thresholding**
```python
if confidence < 0.85:
    # Low confidence, might be unclear
    piece_type = "unknown"
    # Ask user or skip this square
```

### **Ensemble Methods**
Combine multiple models for better accuracy:
- Model 1: Detects color (white/black)
- Model 2: Detects piece type
- Final: Combine both predictions

---

## 📚 Recommended Libraries

### **For Transfer Learning:**
- TensorFlow / Keras (easiest)
- PyTorch (more control)

### **For Traditional ML:**
- scikit-learn (complete toolkit)
- scikit-image (HOG features)

### **For Data Processing:**
- OpenCV (image processing)
- PIL/Pillow (image loading)
- NumPy (array operations)

### **For Visualization:**
- matplotlib (plots, confusion matrix)
- seaborn (prettier plots)

---

## 🎓 Learning Resources

### **Tutorials:**
1. "Transfer Learning with Keras" - TensorFlow docs
2. "Image Classification with scikit-learn" - scikit-learn docs
3. "HOG + SVM for Object Recognition" - PyImageSearch

### **Similar Projects:**
- ChessVision (piece detection)
- LiveChess2FEN (board recognition)
- Various GitHub chess AI projects

### **Papers:**
- "Deep Learning for Chess Position Recognition"
- "Real-time Chess Position Recognition using CNNs"

---

## 🚀 Next Steps After Training

Once you have a trained model:

1. **Integrate with GUI** - Replace color-only detection
2. **Handle Special Moves** - Castling, en passant, promotion
3. **Add Move Prediction** - Suggest best moves with visual overlay
4. **Build Move Database** - Track all games played
5. **Add Opening Book** - Recognize and name openings
6. **Multi-board Support** - Train on different chess sets

---

## 📊 Expected Timeline

**Total Time to Full Piece Detection:**

| Phase | Time | Effort |
|-------|------|--------|
| Setup & Data Collection | 3-5 hours | High |
| Training (Transfer Learning) | 1-2 hours | Low |
| Evaluation & Tuning | 2-3 hours | Medium |
| Integration & Testing | 2-4 hours | Medium |
| **TOTAL** | **8-14 hours** | **Active work** |

**Plus automated training time:** 1-2 hours (can run overnight)

---

## ✅ Success Criteria

Your model is ready when:

✅ Validation accuracy > 95%
✅ All pieces correctly identified on real board
✅ Confidence scores > 90% for clear images
✅ Confusion matrix shows <2% cross-class errors
✅ Works in your actual lighting conditions
✅ Inference fast enough for real-time use

---

**Ready to start? Run the data collection tool I'm creating next!** 🎯
