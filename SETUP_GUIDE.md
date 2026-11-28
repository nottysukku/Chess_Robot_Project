# Chess Robot - Step by Step Setup Guide

## 📋 Prerequisites Checklist
- [x] Python installed
- [x] Camera working (Iriun)
- [x] Chessboard and pieces
- [ ] Dependencies installed
- [ ] Stockfish downloaded
- [ ] Calibration complete

---

## 🎮 TWO GAME MODES AVAILABLE

### 1️⃣ **GUI MODE** (RECOMMENDED) - Full Gaming Experience
- ✅ Live camera feed
- ✅ Visual move arrows and highlights
- ✅ Voice announcements (AI speaks moves!)
- ✅ Choose White or Black
- ✅ Professional gaming interface
- ✅ Real-time board overlay

### 2️⃣ **Terminal Mode** - Simple text-based
- Basic move detection
- Text output only
- No GUI

---

## STEP 1: Install Python Dependencies

### For GUI Mode (RECOMMENDED):
Double-click: `install_gui.bat`

OR manually run:
```powershell
pip install opencv-python numpy python-chess pillow pyttsx3
```

### For Terminal Mode:
```powershell
pip install opencv-python numpy python-chess
```

---

## STEP 2: Download Stockfish

1. Go to: https://stockfishchess.org/download/
2. Download: **Windows x64 AVX2** (for modern Intel/AMD)
3. Extract to your project folder

**Your folder should look like:**
```
Chess_Robot_Project/
  ├── stockfish/
  │   └── stockfish-windows-x86-64-avx2.exe
  ├── calibrate_perspective.py
  ├── chessboard_mapper.py
  ├── chess_game.py
  └── perspective.npy (created after calibration)
```

---

## STEP 3: Calibrate Camera (ONE TIME ONLY)

Run calibration:
```powershell
python calibrate_perspective.py
```

**What to do:**
1. Window opens showing camera view
2. Click 4 corners of the chessboard:
   - Top-left corner of board
   - Top-right corner
   - Bottom-right corner
   - Bottom-left corner
3. Window closes automatically
4. File `perspective.npy` is created ✅

**IMPORTANT:** 
- Click on the BOARD corners, not the table
- Click in screen order (doesn't matter if board is rotated)
- After this, NEVER move the camera or board

---

## STEP 4: Test Board Detection (Optional but Recommended)

```powershell
python chessboard_mapper.py
```

**Expected output:**
- Window shows warped board with green grid
- Grid aligns perfectly with squares
- Terminal shows detected board position

Press ESC to close window.

---

## STEP 5: START PLAYING CHESS! 🎮

### 🌟 GUI MODE (RECOMMENDED):
```powershell
python chess_game_gui.py
```

### 📟 Terminal Mode:
```powershell
python chess_game.py
```

---

## 🎮 How to Play - GUI MODE

### Game Setup:

1. **Set up pieces** in starting position on the board
2. **Run:** `python chess_game_gui.py`
3. **Choose your color:** Click "PLAY WHITE" or "PLAY BLACK"
4. **Click:** "START GAME"
5. **Click:** "DETECT MOVE" to capture initial position

### Each Turn:

**YOUR TURN:**
1. Make your move on the physical board
2. Click "🔍 DETECT MOVE"
3. ✅ Move is validated
4. 🎵 Confirmation sound plays

**COMPUTER'S TURN:**
1. 🤖 AI thinks automatically
2. 🔊 AI announces move with voice: "I play E4. Move from E2 to E4"
3. 📹 **PURPLE ARROW** shows the move on live video feed
4. 📍 **HIGHLIGHTED SQUARES** show from/to positions
5. **YOU** physically move the piece on the board
6. Click "DETECT MOVE" when ready for your next move

### Visual Features:

- **🟢 Green Grid:** Square alignment on live feed
- **🟣 Purple Arrow:** AI's move direction
- **🟠 Orange/Purple Boxes:** From and To squares highlighted
- **🟡 Yellow Labels:** Board coordinates (a-h, 1-8)
- **📊 Board Display:** Real-time chess position on right panel
- **💬 Status Updates:** Live game status and instructions

---

## ⚙️ Troubleshooting

### "Camera not detected"
- Check if Iriun is running
- Try `CAMERA_INDEX = 1` or `2` in chess_game.py

### "perspective.npy not found"
- Run `python calibrate_perspective.py` first

### "Failed to load Stockfish"
- Check STOCKFISH_PATH in chess_game.py
- Make sure path matches your stockfish.exe location
- Example: `stockfish/stockfish-windows-x86-64-avx2.exe`

### "No move detected"
- Check if lighting is consistent
- Make sure you moved exactly ONE piece
- Try adjusting EMPTY_THRESHOLD in chess_game.py

### Grid doesn't align
- Open chess_game.py
- Adjust TOP, BOTTOM, LEFT, RIGHT values (around line 11-14)

---

## 🎯 Current Limitations (Normal)

❌ **Not supported yet:**
- Castling (move king first, then rook manually)
- En passant (make capture normally)
- Pawn promotion (just replace with queen)
- Piece type detection (only color detected)

✅ **These will work fine:**
- Normal moves
- Captures
- Check/checkmate detection
- Legal move validation

---

## 🚀 Next Steps (After This Works)

1. **Phase 2:** Improve detection (handle special moves)
2. **Phase 3:** Add GUI with highlighted moves
3. **Phase 4:** STM32 integration for motor control
4. **Phase 5:** Gantry system for automatic piece movement

---

## 📞 Quick Reference

| Command | Purpose |
|---------|---------|
| `python calibrate_perspective.py` | One-time camera calibration |
| `python chessboard_mapper.py` | Test board detection |
| `python chess_game_gui.py` | **PLAY CHESS (GUI MODE)** ⭐ |
| `python chess_game.py` | Play chess (terminal mode) |
| `install_gui.bat` | Install GUI dependencies |

---

## 🎮 YOU ARE READY TO PLAY!

### For the FULL EXPERIENCE:
```powershell
python chess_game_gui.py
```

**Features:**
- 📹 Live camera feed with grid overlay
- 🎯 Visual move arrows and highlights
- 🔊 AI voice announcements
- 💡 Glowing highlights for AI moves
- 🎨 Professional gaming interface
- ⚪⚫ Choose to play White or Black

Make your first move, click "DETECT MOVE", and watch the AI respond! 🤖♟️
