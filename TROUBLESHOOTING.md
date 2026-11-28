# 🔧 Troubleshooting Guide - Camera Detection Issues

## 🚨 Problem: Camera beeps constantly / Can't detect moves

### ✅ SOLUTIONS IMPLEMENTED:

The updated GUI now has:

1. **⏱️ Detection Cooldown** - Prevents rapid repeated detections (1 second minimum between clicks)
2. **🎚️ Threshold Sliders** - Adjust detection sensitivity in real-time
3. **🐛 Debug Mode** - Shows what pieces are being detected
4. **📊 Change Counter** - Shows exactly how many squares changed

---

## 🎚️ How to Use the New Controls:

### **DETECTION TUNING Panel (Bottom Right)**

#### 1. **Empty Square Slider (100-255)**
- **Higher value** = More sensitive (detects lighter squares as empty)
- **Lower value** = Less sensitive (darker squares still count as empty)
- **Default: 180**

**How to adjust:**
- If pieces are NOT detected → Lower this value (try 150-170)
- If empty squares show pieces → Raise this value (try 190-210)

#### 2. **White/Black Split Slider (50-200)**
- **Higher value** = More squares detected as white
- **Lower value** = More squares detected as black
- **Default: 120**

**How to adjust:**
- If white pieces detected as black → Raise this value (try 130-150)
- If black pieces detected as white → Lower this value (try 100-110)

#### 3. **🐛 DEBUG MODE Button**
- Click to toggle ON/OFF
- **ON**: Shows circles on detected pieces in live video
  - White circles = White pieces
  - Gray circles = Black pieces
  - Red letters = P or p

**Use this to:**
- See exactly what the camera detects
- Verify pieces are in correct positions
- Check if empty squares are truly empty

---

## 🔍 Step-by-Step Diagnosis:

### **If beeping constantly:**

1. **Turn on DEBUG MODE** (click 🐛 button)
   - Look at live video feed
   - Do you see circles on ALL pieces?
   - Are empty squares truly empty (no circles)?

2. **If pieces are missing:**
   - Lower "Empty Square" slider by 10-20 points
   - Watch debug view update in real-time
   - Pieces should appear as circles

3. **If too many false detections:**
   - Raise "Empty Square" slider by 10-20 points
   - Empty squares should have no circles

4. **If colors are wrong:**
   - Adjust "White/Black Split" slider
   - White pieces should be white circles
   - Black pieces should be gray circles

### **If moves not detected:**

1. **Check the status message** after clicking DETECT MOVE
   - "0 changes" = Board looks identical
   - "1 change" = Only one square changed (need 2)
   - "3+ changes" = Too many changes (should be exactly 2)

2. **Wait at least 1 second** between DETECT MOVE clicks
   - Status shows "⏳ Wait 1s between detections"

3. **Make sure you moved exactly ONE piece**
   - Normal move = 2 squares change (from → to)
   - Capture = 2 squares change (remove + place)

---

## 🎯 Optimal Settings by Lighting:

### **Bright Room (lots of light):**
```
Empty Square: 190-210
White/Black Split: 130-150
```

### **Normal Room (average light):**
```
Empty Square: 170-190
White/Black Split: 110-130
```

### **Dim Room (low light):**
```
Empty Square: 150-170
White/Black Split: 90-110
```

---

## 🐛 Using Debug Mode Effectively:

### **Step 1:** Enable Debug Mode
- Click "🐛 DEBUG MODE: OFF" button
- Button turns green: "🐛 DEBUG MODE: ON"

### **Step 2:** Look at Live Video
- You should see:
  - 🟢 Green grid (8x8)
  - ⚪ White circles on white pieces
  - ⚫ Gray circles on black pieces
  - 🔴 Red P or p letters

### **Step 3:** Verify Detection
- Count circles - should match number of pieces on board
- Starting position = 32 circles (16 white + 16 black)
- Check colors are correct

### **Step 4:** Adjust Sliders
- Move sliders while watching video
- Circles appear/disappear in real-time
- Stop when detection matches reality

### **Step 5:** Turn Off Debug Mode
- Click button again: "🐛 DEBUG MODE: OFF"
- Cleaner video feed for gameplay

---

## 📋 Common Issues & Fixes:

### **Issue: Empty squares show pieces (false positives)**
**Fix:** 
- Increase "Empty Square" slider → 200+
- Check for shadows on board
- Improve lighting uniformity

### **Issue: Real pieces not detected (false negatives)**
**Fix:**
- Decrease "Empty Square" slider → 160-
- Check if pieces are too similar to board color
- Add more light

### **Issue: All pieces detected as same color**
**Fix:**
- Adjust "White/Black Split" slider
- Make sure white/black pieces have contrast
- Check camera exposure settings

### **Issue: Detection works, but wrong moves**
**Fix:**
- Calibration might be off
- Re-run: `python calibrate_perspective.py`
- Click corners more precisely

### **Issue: Can't click DETECT MOVE (grayed out)**
**Fix:**
- Game not started - Click "▶️ START GAME" first
- AI is thinking - Wait for AI to finish
- Cooldown active - Wait 1 second

---

## 🔄 Quick Reset Procedure:

If detection is completely wrong:

1. Click "🔄 NEW GAME"
2. Turn on "🐛 DEBUG MODE"
3. Adjust both sliders until circles match reality
4. Turn off debug mode
5. Click "▶️ START GAME"
6. Try again

---

## 💡 Pro Tips:

✅ **Best Practices:**
- Use consistent lighting
- Avoid shadows on board
- Keep camera and board still
- Wait for voice confirmation before next move
- Use debug mode to verify settings

✅ **Optimal Setup:**
- Overhead light (not side light)
- White/light colored table surface
- High contrast pieces
- Camera perpendicular to board

❌ **Avoid:**
- Moving camera during game
- Touching multiple pieces at once
- Rapid clicking DETECT MOVE
- Playing in changing light (sunset, moving shadows)

---

## 📞 Still Having Issues?

### Try this diagnostic sequence:

1. **Close the game**
2. **Run test:** `python chessboard_mapper.py`
   - Does grid align perfectly?
   - Do pieces show correctly in terminal?
3. **If NO:** Re-calibrate camera
   - `python calibrate_perspective.py`
4. **If YES:** Issue is with thresholds
   - Use sliders in GUI to adjust

---

## 🎯 Quick Settings Template:

**Copy your working settings here:**
```
Empty Square Threshold: _______
White/Black Split: _______
Camera Index: _______
Lighting: Bright / Normal / Dim
```

---

**The updated GUI should now work MUCH better!** 

Run: `python chess_game_gui.py`

Use the sliders and debug mode to dial in perfect detection! 🎮
