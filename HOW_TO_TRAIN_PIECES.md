# 🤖 How to Train Piece Detection Model

## 📋 Quick Overview

Your current system detects **piece color only** (white/black).
To detect **piece types** (pawn, rook, knight, etc.), you need to train a machine learning model.

---

## 🎯 What You'll Get

After training, your system will:
- ✅ Recognize all 12 piece types (♙♘♗♖♕♔♟♞♝♜♛♚)
- ✅ Generate accurate FEN notation
- ✅ Detect illegal moves (pawn moving like knight)
- ✅ Handle special moves (castling, promotion, en passant)
- ✅ Work in your exact lighting/board setup

---

## 🚀 3-STEP PROCESS

### **STEP 1: Collect Training Data** (3-4 hours)

```bash
python collect_piece_data.py
```

**What to do:**
1. Window opens showing your board with grid
2. Click on a square with a piece
3. Press the key for that piece:
   - **White:** 1=Pawn, 2=Knight, 3=Bishop, 4=Rook, 5=Queen, 6=King
   - **Black:** 7=Pawn, 8=Knight, 9=Bishop, 0=Rook, Q=Queen, K=King
   - **Empty:** E
4. Image is automatically saved
5. Repeat 100-200 times per piece type

**Tips:**
- Move pieces to different squares (collect from all areas)
- Vary positions slightly
- Include some shadows/angles
- Don't forget empty squares!

**Target:** 100-200 images × 13 types = 1300-2600 total images

---

### **STEP 2: Train the Model** (1-2 hours + automated training time)

```bash
pip install tensorflow scikit-learn matplotlib seaborn
python train_piece_classifier.py
```

**What happens:**
1. Loads your collected images
2. Uses Transfer Learning (MobileNetV2 pre-trained on ImageNet)
3. Trains for 50 epochs (~1 hour on CPU, 15 min on GPU)
4. Fine-tunes for better accuracy (optional)
5. Saves model to `models/piece_classifier.h5`

**Expected Output:**
```
✅ Validation Accuracy: 95-98%
📊 Confusion matrix saved
💾 Model saved: models/piece_classifier.h5
```

**If accuracy is low (<90%):**
- Collect more training images
- Check if pieces are distinguishable
- Improve lighting consistency

---

### **STEP 3: Test the Model** (30 minutes)

```bash
python test_piece_classifier.py
```

**What to do:**
1. Set up pieces on your board
2. Press SPACE to detect
3. Verify detected pieces match reality
4. Press S to save FEN

**Success Criteria:**
- ✅ All pieces correctly identified
- ✅ Confidence scores > 90%
- ✅ FEN matches actual position

---

## 🎓 Training Methods Comparison

| Method | Accuracy | Training Time | Dataset Size | Best For |
|--------|----------|---------------|--------------|----------|
| **Transfer Learning** (MobileNetV2) | 95-98% | 1-2 hours | 1300-2600 images | **Recommended** - Best balance |
| Traditional ML (HOG+SVM) | 85-92% | 10-20 min | 600-1200 images | Fast prototyping |
| Custom CNN | 93-97% | 3-5 hours | 2400-6000 images | Maximum control |

**We use Transfer Learning** because:
- Pre-trained on millions of images
- Works well with limited data
- Fast inference
- Easy to train

---

## 📊 Data Collection Strategy

### **Minimum Requirements**

| Piece Type | Minimum Images | Recommended |
|------------|----------------|-------------|
| Each piece (wp, wn, etc.) | 50 | 100-200 |
| Empty squares | 50 | 150-200 |
| **TOTAL** | **650** | **1500-2600** |

### **Collection Tips**

✅ **DO:**
- Capture from multiple squares (a1, a2, b1, b2, etc.)
- Vary piece positions slightly (centered, off-center)
- Include normal game positions
- Capture in your actual playing lighting

❌ **DON'T:**
- Collect all from same square
- Touch/blur pieces during capture
- Change lighting dramatically
- Rotate camera between captures

### **Time Estimate**

- **Fast:** 5-10 images per minute → 3-4 hours total
- **Careful:** 3-5 images per minute → 5-8 hours total

**Recommended:** Take breaks, collect over 2-3 days

---

## 🧠 How Transfer Learning Works

```
Pre-trained MobileNetV2 (Frozen)
    ↓
Recognizes: edges, textures, shapes
    ↓
Your Custom Head (Trainable)
    ↓
Learns: "This shape = white knight"
    ↓
Outputs: 13 classes (12 pieces + empty)
```

**Advantages:**
- Already knows what "edges" and "shapes" are
- You only train final classification layer
- Much faster than training from scratch
- Works with less data

---

## 📁 Files Created

After completing all steps:

```
piece_dataset/
  ├── train/          (80% of images)
  │   ├── wp/         (white pawn images)
  │   ├── wn/         (white knight images)
  │   └── ...
  └── val/            (20% of images)
      ├── wp/
      └── ...

models/
  ├── piece_classifier.h5          (trained model)
  ├── piece_classifier_best.h5     (best checkpoint)
  └── model_info.txt               (training details)

training_history.png                (accuracy/loss graphs)
confusion_matrix.png                (which pieces confused)
```

---

## 🔧 Integration with Your Chess GUI

After training, update `chess_game_gui.py`:

### **Option 1: Full Replacement**

Replace `detect_board_matrix()` function with:

```python
import tensorflow as tf

# Load model (once at startup)
self.piece_model = tf.keras.models.load_model('models/piece_classifier.h5')

def detect_board_matrix(self, img):
    board_matrix = []
    
    for row in range(8):
        row_data = []
        for col in range(8):
            square = get_square(img, row, col)
            
            # Preprocess
            square_resized = cv2.resize(square, (96, 96))
            square_batch = np.expand_dims(square_resized, axis=0)
            
            # Predict
            pred = self.piece_model.predict(square_batch, verbose=0)[0]
            class_idx = np.argmax(pred)
            
            # Map to FEN character
            pieces = ['P','N','B','R','Q','K',
                     'p','n','b','r','q','k','.']
            row_data.append(pieces[class_idx])
        
        board_matrix.append(row_data)
    
    return board_matrix
```

### **Option 2: Hybrid Mode**

Use ML only when confidence is high, fallback to color detection:

```python
def detect_piece(self, square):
    # ML prediction
    piece, confidence = self.ml_detect(square)
    
    if confidence > 0.9:
        return piece  # High confidence, use ML
    else:
        # Fallback to color-based
        return self.color_detect(square)
```

---

## 🐛 Troubleshooting

### **"Not enough images"**
- Collect more! 50 per class is minimum, 100+ is better
- Use data collection tool for 1-2 more hours

### **"Accuracy only 70-80%"**
- Collect more varied images
- Check if pieces are visually distinct
- Improve lighting consistency
- Try training for more epochs (100 instead of 50)

### **"Model confuses Queen and King"**
- Normal - they look similar!
- Collect 50+ more images of just queens and kings
- Take close-up, well-lit examples

### **"Training takes forever"**
- Expected on CPU (1-2 hours)
- Run overnight or get GPU
- Reduce batch size if running out of memory

### **"Model works in training, fails on real board"**
- Training data doesn't match real usage
- Collect more images in actual game conditions
- Check lighting at game time vs collection time

---

## 📈 Expected Timeline

| Phase | Time | Can Skip? |
|-------|------|-----------|
| **Data Collection** | 3-6 hours | No |
| **Training Setup** | 30 min | No |
| **Model Training** | 1-2 hours (automatic) | No |
| **Testing** | 30 min | No |
| **Integration** | 1-2 hours | No |
| **Fine-tuning** | 1-2 hours | Yes |
| **TOTAL** | **8-14 hours** | Active work |

**Realistic schedule:** One weekend project

---

## ✅ Success Checklist

You're ready to integrate when:

- ✅ Collected 100+ images per piece type
- ✅ Training accuracy > 95%
- ✅ Validation accuracy > 93%
- ✅ Confusion matrix shows <3% errors
- ✅ Test on real board shows correct pieces
- ✅ All pieces have confidence > 85%

---

## 🎯 Next Steps After Training

1. **Integrate with GUI** - Replace color detection
2. **Test full games** - Play several games to verify
3. **Handle edge cases** - Promotions, castling
4. **Improve robustness** - Collect more data over time
5. **Add features** - Move prediction, opening recognition

---

## 📚 Learn More

- **Full Guide:** [PIECE_DETECTION_TRAINING_GUIDE.md](PIECE_DETECTION_TRAINING_GUIDE.md)
- **TensorFlow Docs:** https://www.tensorflow.org/tutorials/images/transfer_learning
- **Similar Projects:** Search "chess piece recognition" on GitHub

---

## 🆘 Need Help?

**Common questions:**

**Q: Do I need a GPU?**
A: No, but it's 5-10x faster. CPU training works fine (1-2 hours).

**Q: Can I use my phone camera (Iriun)?**
A: Yes! That's perfect. Collect data with the same camera you'll use for playing.

**Q: What if I have a different chess set later?**
A: Re-collect data (or add to existing) and retrain. Takes 1-2 hours.

**Q: Is 50 images per piece enough?**
A: Bare minimum. 100+ recommended. 200+ for best results.

**Q: Can I use images from the internet?**
A: No! Must use YOUR camera, YOUR board, YOUR lighting. Otherwise it won't work in real games.

---

**START NOW:**
```bash
python collect_piece_data.py
```

**Collect 100 images per piece type, then move to training!** 🎓
