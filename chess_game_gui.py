import cv2
import numpy as np
import chess
import chess.engine
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
import pyttsx3
import winsound

# =============================
# CONFIG
# =============================
CAMERA_INDEX = 0
BOARD_SIZE = 800
PERSPECTIVE_FILE = "perspective.npy"
STOCKFISH_PATH = "stockfish/stockfish-windows-x86-64-avx2.exe"

# Crop margins
TOP = 0
BOTTOM = 0
LEFT = 0
RIGHT = 0

# Thresholds (adjustable)
EMPTY_THRESHOLD = 180
WHITE_BLACK_THRESHOLD = 120

# Detection stability
MIN_DETECTION_INTERVAL = 1.0  # Minimum seconds between detections

# GUI Colors
BG_COLOR = "#1a1a2e"
PANEL_COLOR = "#16213e"
TEXT_COLOR = "#eaeaea"
ACCENT_COLOR = "#0f4c75"
HIGHLIGHT_COLOR = "#3282b8"
SUCCESS_COLOR = "#2ecc71"
ERROR_COLOR = "#e74c3c"
AI_COLOR = "#9b59b6"

class ChessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("♟️ Chess Robot - AI Vision System")
        self.root.configure(bg=BG_COLOR)
        
        # Game state
        self.board = chess.Board()
        self.engine = None
        self.prev_matrix = None
        self.M = None
        self.player_color = chess.WHITE
        self.game_active = False
        self.camera_running = False
        self.last_detection_time = 0
        self.detecting = False
        
        # Rotation state
        self.rotation_angle = 0  # 0, 90, 180, 270
        
        # Detection thresholds (adjustable)
        self.empty_threshold = EMPTY_THRESHOLD
        self.wb_threshold = WHITE_BLACK_THRESHOLD
        
        # Debug mode
        self.show_debug = False
        
        # Video
        self.cap = None
        self.current_frame = None
        self.video_label = None
        
        # Text-to-speech
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
        
        # AI move to display
        self.ai_last_move = None
        
        self.setup_ui()
        self.load_perspective()
        self.init_engine()
        
    def setup_ui(self):
        # Main container
        main_container = tk.Frame(self.root, bg=BG_COLOR)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Video Feed
        left_panel = tk.Frame(main_container, bg=PANEL_COLOR, bd=2, relief=tk.RAISED)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Video title
        video_title = tk.Label(left_panel, text="📹 LIVE BOARD VIEW", 
                              bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR, 
                              font=("Arial", 16, "bold"))
        video_title.pack(pady=10)
        
        # Rotation controls
        rotation_frame = tk.Frame(left_panel, bg=PANEL_COLOR)
        rotation_frame.pack(pady=5)
        
        tk.Label(rotation_frame, text="🔄 Rotate View:", 
                bg=PANEL_COLOR, fg=TEXT_COLOR, 
                font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=5)
        
        self.rotate_ccw_btn = tk.Button(rotation_frame, text="↶ 90° CCW", 
                                        command=self.rotate_ccw,
                                        bg=ACCENT_COLOR, fg="white", 
                                        font=("Arial", 10, "bold"),
                                        width=12, relief=tk.RAISED, bd=2)
        self.rotate_ccw_btn.pack(side=tk.LEFT, padx=3)
        
        self.rotate_cw_btn = tk.Button(rotation_frame, text="↷ 90° CW", 
                                       command=self.rotate_cw,
                                       bg=ACCENT_COLOR, fg="white", 
                                       font=("Arial", 10, "bold"),
                                       width=12, relief=tk.RAISED, bd=2)
        self.rotate_cw_btn.pack(side=tk.LEFT, padx=3)
        
        self.rotation_label = tk.Label(rotation_frame, text="0°", 
                                       bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR, 
                                       font=("Arial", 10, "bold"))
        self.rotation_label.pack(side=tk.LEFT, padx=5)
        
        # Video display
        self.video_label = tk.Label(left_panel, bg="black")
        self.video_label.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Move instruction label (overlay)
        self.instruction_label = tk.Label(left_panel, text="", 
                                         bg=PANEL_COLOR, fg=TEXT_COLOR,
                                         font=("Arial", 14, "bold"), 
                                         wraplength=600)
        self.instruction_label.pack(pady=5)
        
        # Right panel - Controls and Info
        right_panel = tk.Frame(main_container, bg=PANEL_COLOR, bd=2, relief=tk.RAISED)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        right_panel.config(width=350)
        
        # Title
        title = tk.Label(right_panel, text="♟️ CHESS ROBOT", 
                        bg=PANEL_COLOR, fg=TEXT_COLOR,
                        font=("Arial", 20, "bold"))
        title.pack(pady=15)
        
        # Status Frame
        status_frame = tk.LabelFrame(right_panel, text="STATUS", 
                                     bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                     font=("Arial", 12, "bold"))
        status_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.status_label = tk.Label(status_frame, text="⚪ Ready to start", 
                                    bg=PANEL_COLOR, fg=TEXT_COLOR,
                                    font=("Arial", 11), wraplength=300)
        self.status_label.pack(pady=10, padx=10)
        
        # Color Selection
        color_frame = tk.LabelFrame(right_panel, text="CHOOSE YOUR COLOR", 
                                   bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                   font=("Arial", 12, "bold"))
        color_frame.pack(fill=tk.X, padx=10, pady=10)
        
        color_btn_frame = tk.Frame(color_frame, bg=PANEL_COLOR)
        color_btn_frame.pack(pady=10)
        
        self.white_btn = tk.Button(color_btn_frame, text="⬜ PLAY WHITE", 
                                   command=lambda: self.select_color(chess.WHITE),
                                   bg=SUCCESS_COLOR, fg="white", 
                                   font=("Arial", 11, "bold"),
                                   width=15, height=2, relief=tk.RAISED, bd=3)
        self.white_btn.pack(side=tk.LEFT, padx=5)
        
        self.black_btn = tk.Button(color_btn_frame, text="⬛ PLAY BLACK", 
                                   command=lambda: self.select_color(chess.BLACK),
                                   bg=PANEL_COLOR, fg=TEXT_COLOR, 
                                   font=("Arial", 11, "bold"),
                                   width=15, height=2, relief=tk.RAISED, bd=3)
        self.black_btn.pack(side=tk.LEFT, padx=5)
        
        # Game Controls
        control_frame = tk.LabelFrame(right_panel, text="GAME CONTROLS", 
                                     bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                     font=("Arial", 12, "bold"))
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.start_btn = tk.Button(control_frame, text="▶️ START GAME", 
                                   command=self.start_game,
                                   bg=SUCCESS_COLOR, fg="white", 
                                   font=("Arial", 12, "bold"),
                                   height=2, relief=tk.RAISED, bd=3)
        self.start_btn.pack(fill=tk.X, padx=10, pady=5)
        
        self.detect_btn = tk.Button(control_frame, text="🔍 DETECT MOVE", 
                                    command=self.detect_move,
                                    bg=HIGHLIGHT_COLOR, fg="white", 
                                    font=("Arial", 12, "bold"),
                                    height=2, relief=tk.RAISED, bd=3,
                                    state=tk.DISABLED)
        self.detect_btn.pack(fill=tk.X, padx=10, pady=5)
        
        self.reset_btn = tk.Button(control_frame, text="🔄 NEW GAME", 
                                   command=self.reset_game,
                                   bg=ACCENT_COLOR, fg="white", 
                                   font=("Arial", 12, "bold"),
                                   height=2, relief=tk.RAISED, bd=3)
        self.reset_btn.pack(fill=tk.X, padx=10, pady=5)
        
        # Board Display
        board_frame = tk.LabelFrame(right_panel, text="BOARD POSITION", 
                                   bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                   font=("Arial", 12, "bold"))
        board_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.board_text = tk.Text(board_frame, bg="#0a0a0a", fg="#00ff00", 
                                 font=("Courier", 10), height=12, width=25,
                                 relief=tk.SUNKEN, bd=2)
        self.board_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Move History
        history_frame = tk.LabelFrame(right_panel, text="LAST MOVE", 
                                     bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                     font=("Arial", 12, "bold"))
        history_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.last_move_label = tk.Label(history_frame, text="No moves yet", 
                                       bg=PANEL_COLOR, fg=TEXT_COLOR,
                                       font=("Arial", 11))
        self.last_move_label.pack(pady=10)
        
        # Threshold Controls
        threshold_frame = tk.LabelFrame(right_panel, text="DETECTION TUNING", 
                                       bg=PANEL_COLOR, fg=HIGHLIGHT_COLOR,
                                       font=("Arial", 12, "bold"))
        threshold_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Empty threshold
        empty_label = tk.Label(threshold_frame, text="Empty Square:", 
                              bg=PANEL_COLOR, fg=TEXT_COLOR, font=("Arial", 10))
        empty_label.pack(pady=(5,0))
        
        self.empty_scale = tk.Scale(threshold_frame, from_=100, to=255, 
                                   orient=tk.HORIZONTAL, bg=PANEL_COLOR, 
                                   fg=TEXT_COLOR, highlightthickness=0,
                                   command=self.update_thresholds)
        self.empty_scale.set(EMPTY_THRESHOLD)
        self.empty_scale.pack(fill=tk.X, padx=10)
        
        # WB threshold
        wb_label = tk.Label(threshold_frame, text="White/Black Split:", 
                           bg=PANEL_COLOR, fg=TEXT_COLOR, font=("Arial", 10))
        wb_label.pack(pady=(5,0))
        
        self.wb_scale = tk.Scale(threshold_frame, from_=50, to=200, 
                                orient=tk.HORIZONTAL, bg=PANEL_COLOR, 
                                fg=TEXT_COLOR, highlightthickness=0,
                                command=self.update_thresholds)
        self.wb_scale.set(WHITE_BLACK_THRESHOLD)
        self.wb_scale.pack(fill=tk.X, padx=10)
        
        # Debug toggle
        self.debug_btn = tk.Button(threshold_frame, text="🐛 DEBUG MODE: OFF", 
                                   command=self.toggle_debug,
                                   bg=PANEL_COLOR, fg=TEXT_COLOR, 
                                   font=("Arial", 10),
                                   relief=tk.RAISED, bd=2)
        self.debug_btn.pack(fill=tk.X, padx=10, pady=5)
        
        self.update_board_display()
        
    def select_color(self, color):
        self.player_color = color
        
        if color == chess.WHITE:
            self.white_btn.config(bg=SUCCESS_COLOR, fg="white", relief=tk.SUNKEN)
            self.black_btn.config(bg=PANEL_COLOR, fg=TEXT_COLOR, relief=tk.RAISED)
            self.speak("You are playing white")
            self.update_status("⚪ You are playing WHITE")
        else:
            self.black_btn.config(bg=SUCCESS_COLOR, fg="white", relief=tk.SUNKEN)
            self.white_btn.config(bg=PANEL_COLOR, fg=TEXT_COLOR, relief=tk.RAISED)
            self.speak("You are playing black")
            self.update_status("⚫ You are playing BLACK")
    
    def update_thresholds(self, value=None):
        """Update detection thresholds from sliders"""
        self.empty_threshold = self.empty_scale.get()
        self.wb_threshold = self.wb_scale.get()
    
    def toggle_debug(self):
        """Toggle debug mode to show detected matrix"""
        self.show_debug = not self.show_debug
        if self.show_debug:
            self.debug_btn.config(text="🐛 DEBUG MODE: ON", bg=SUCCESS_COLOR, fg="white")
        else:
            self.debug_btn.config(text="🐛 DEBUG MODE: OFF", bg=PANEL_COLOR, fg=TEXT_COLOR)
    
    def rotate_cw(self):
        """Rotate view clockwise by 90 degrees"""
        self.rotation_angle = (self.rotation_angle + 90) % 360
        self.rotation_label.config(text=f"{self.rotation_angle}°")
        self.speak(f"Rotated to {self.rotation_angle} degrees")
    
    def rotate_ccw(self):
        """Rotate view counter-clockwise by 90 degrees"""
        self.rotation_angle = (self.rotation_angle - 90) % 360
        self.rotation_label.config(text=f"{self.rotation_angle}°")
        self.speak(f"Rotated to {self.rotation_angle} degrees")
    
    def rotate_image(self, img):
        """Rotate image based on current rotation angle"""
        if self.rotation_angle == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation_angle == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        elif self.rotation_angle == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return img
    
    def load_perspective(self):
        try:
            self.M = np.load(PERSPECTIVE_FILE)
            self.update_status("✅ Camera calibration loaded")
        except:
            messagebox.showerror("Error", 
                               "perspective.npy not found!\n\n"
                               "Run calibrate_perspective.py first.")
            self.root.quit()
    
    def init_engine(self):
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
            self.update_status("✅ Stockfish AI ready")
        except Exception as e:
            messagebox.showerror("Error", 
                               f"Failed to load Stockfish:\n{e}\n\n"
                               f"Check STOCKFISH_PATH in code.")
    
    def start_game(self):
        if not self.game_active:
            self.game_active = True
            self.board = chess.Board()
            self.prev_matrix = None
            self.ai_last_move = None
            
            self.start_btn.config(state=tk.DISABLED)
            self.detect_btn.config(state=tk.NORMAL)
            self.white_btn.config(state=tk.DISABLED)
            self.black_btn.config(state=tk.DISABLED)
            
            self.update_board_display()
            self.speak("Game started. Good luck!")
            
            # Start camera feed
            if not self.camera_running:
                self.camera_running = True
                threading.Thread(target=self.video_loop, daemon=True).start()
            
            # If playing black, AI moves first
            if self.player_color == chess.BLACK:
                self.update_status("🤖 AI is thinking...")
                threading.Thread(target=self.ai_move, daemon=True).start()
            else:
                self.update_status("⚪ Your turn - Make your move!")
                self.instruction_label.config(text="Make your move on the board, then click 'DETECT MOVE'",
                                            fg=SUCCESS_COLOR)
    
    def reset_game(self):
        self.game_active = False
        self.board = chess.Board()
        self.prev_matrix = None
        self.ai_last_move = None
        
        self.start_btn.config(state=tk.NORMAL)
        self.detect_btn.config(state=tk.DISABLED)
        self.white_btn.config(state=tk.NORMAL)
        self.black_btn.config(state=tk.NORMAL)
        
        self.update_board_display()
        self.update_status("⚪ Game reset - Ready to start")
        self.last_move_label.config(text="No moves yet")
        self.instruction_label.config(text="")
        self.speak("Game reset")
    
    def video_loop(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        
        while self.camera_running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            self.current_frame = frame.copy()
            
            # Warp perspective
            warped = cv2.warpPerspective(frame, self.M, (BOARD_SIZE, BOARD_SIZE))
            playable = warped[TOP:BOARD_SIZE-BOTTOM, LEFT:BOARD_SIZE-RIGHT]
            
            # Apply rotation
            playable = self.rotate_image(playable)
            
            # Draw grid
            h, w = playable.shape[:2]
            square_size = h // 8
            
            for i in range(9):
                cv2.line(playable, (0, i * square_size), (w, i * square_size), (0, 255, 0), 2)
                cv2.line(playable, (i * square_size, 0), (i * square_size, h), (0, 255, 0), 2)
            
            # Highlight AI's last move
            if self.ai_last_move and self.game_active:
                self.draw_move_arrow(playable, self.ai_last_move, square_size)
            
            # Add labels
            for i in range(8):
                # Files (a-h)
                file_label = chr(ord('a') + i)
                cv2.putText(playable, file_label, 
                           (i * square_size + square_size//2 - 10, h - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                # Ranks (1-8)
                rank_label = str(8 - i)
                cv2.putText(playable, rank_label, 
                           (10, i * square_size + square_size//2 + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Debug mode - show detected pieces
            if self.show_debug and self.current_frame is not None:
                debug_matrix = self.detect_board_matrix(playable)
                for row in range(8):
                    for col in range(8):
                        piece = debug_matrix[row][col]
                        if piece != '.':
                            x = col * square_size + square_size // 2
                            y = row * square_size + square_size // 2
                            color = (255, 255, 255) if piece == 'P' else (100, 100, 100)
                            cv2.circle(playable, (x, y), 15, color, -1)
                            cv2.putText(playable, piece, (x-8, y+8),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Convert to RGB for tkinter
            display_img = cv2.cvtColor(playable, cv2.COLOR_BGR2RGB)
            display_img = cv2.resize(display_img, (640, 640))
            
            img_pil = Image.fromarray(display_img)
            img_tk = ImageTk.PhotoImage(image=img_pil)
            
            self.video_label.configure(image=img_tk)
            self.video_label.image = img_tk
            
            time.sleep(0.03)  # ~30 FPS
        
        if self.cap:
            self.cap.release()
    
    def draw_move_arrow(self, img, move, square_size):
        """Draw an arrow showing the AI's move"""
        from_row = 7 - chess.square_rank(move.from_square)
        from_col = chess.square_file(move.from_square)
        to_row = 7 - chess.square_rank(move.to_square)
        to_col = chess.square_file(move.to_square)
        
        # Calculate centers
        from_center = (from_col * square_size + square_size // 2,
                      from_row * square_size + square_size // 2)
        to_center = (to_col * square_size + square_size // 2,
                    to_row * square_size + square_size // 2)
        
        # Highlight squares
        cv2.rectangle(img, 
                     (from_col * square_size, from_row * square_size),
                     ((from_col + 1) * square_size, (from_row + 1) * square_size),
                     (0, 165, 255), 4)
        
        cv2.rectangle(img, 
                     (to_col * square_size, to_row * square_size),
                     ((to_col + 1) * square_size, (to_row + 1) * square_size),
                     (255, 0, 255), 4)
        
        # Draw arrow
        cv2.arrowedLine(img, from_center, to_center, (255, 0, 255), 5, tipLength=0.3)
        
        # Add text
        cv2.putText(img, "AI MOVE", 
                   (to_center[0] - 40, to_center[1] - square_size // 2 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    
    def detect_move(self):
        if not self.game_active or self.current_frame is None:
            return
        
        # Prevent rapid repeated detections
        current_time = time.time()
        if current_time - self.last_detection_time < MIN_DETECTION_INTERVAL:
            self.update_status(f"⏳ Wait {MIN_DETECTION_INTERVAL}s between detections")
            return
        
        if self.detecting:
            return
        
        self.detecting = True
        self.last_detection_time = current_time
        
        self.update_status("🔍 Detecting move...")
        self.detect_btn.config(state=tk.DISABLED)
        
        # Capture and process board
        warped = cv2.warpPerspective(self.current_frame, self.M, (BOARD_SIZE, BOARD_SIZE))
        playable = warped[TOP:BOARD_SIZE-BOTTOM, LEFT:BOARD_SIZE-RIGHT]
        playable = self.rotate_image(playable)
        curr_matrix = self.detect_board_matrix(playable)
        
        # First move - just store state
        if self.prev_matrix is None:
            self.prev_matrix = curr_matrix
            self.update_status("✅ Initial position captured")
            self.speak("Initial position captured")
            self.detecting = False
            self.detect_btn.config(state=tk.NORMAL)
            
            # If playing black, AI should move now
            if self.player_color == chess.BLACK and self.board.fullmove_number == 1:
                threading.Thread(target=self.ai_move, daemon=True).start()
            else:
                self.update_status("⚪ Your turn - Make your move!")
            return
        
        # Detect move
        move_uci = self.find_move(self.prev_matrix, curr_matrix)
        
        if move_uci:
            try:
                move = chess.Move.from_uci(move_uci)
                
                if move in self.board.legal_moves:
                    self.board.push(move)
                    self.prev_matrix = curr_matrix
                    
                    move_san = self.board.san(move)
                    self.last_move_label.config(text=f"You: {move_san} ({move.uci()})")
                    
                    self.update_status(f"✅ Move accepted: {move_san}")
                    self.speak(f"Move {move_san} accepted")
                    self.play_sound(800, 200)
                    
                    self.update_board_display()
                    
                    # Check game over
                    if self.board.is_game_over():
                        self.detecting = False
                        self.detect_btn.config(state=tk.NORMAL)
                        self.game_over()
                    else:
                        # AI's turn
                        self.detecting = False
                        threading.Thread(target=self.ai_move, daemon=True).start()
                else:
                    self.update_status(f"❌ Illegal move: {move_uci}")
                    self.speak("Illegal move. Try again.")
                    self.play_sound(400, 500)
                    self.detecting = False
                    self.detect_btn.config(state=tk.NORMAL)
            except Exception as e:
                self.update_status(f"❌ Error: {e}")
                self.play_sound(400, 500)
                self.detecting = False
                self.detect_btn.config(state=tk.NORMAL)
        else:
            # Show what changed for debugging
            changes = self.find_changes_debug(self.prev_matrix, curr_matrix)
            change_count = len(changes)
            
            self.update_status(f"❌ No valid move detected ({change_count} changes)")
            
            if change_count == 0:
                self.speak("No changes detected. Make a move.")
            elif change_count == 1:
                self.speak("Only one square changed. Move needs two squares.")
            else:
                self.speak(f"{change_count} squares changed. Move should change exactly two squares.")
            
            self.play_sound(400, 500)
            self.detecting = False
            self.detect_btn.config(state=tk.NORMAL)
    
    def ai_move(self):
        if not self.game_active or self.board.is_game_over():
            return
        
        self.detect_btn.config(state=tk.DISABLED)
        self.update_status("🤖 AI is thinking...")
        self.instruction_label.config(text="", fg=TEXT_COLOR)
        
        try:
            result = self.engine.play(self.board, chess.engine.Limit(time=1.0))
            ai_move = result.move
            
            move_san = self.board.san(ai_move)
            self.board.push(ai_move)
            
            from_sq = chess.square_name(ai_move.from_square).upper()
            to_sq = chess.square_name(ai_move.to_square).upper()
            
            self.ai_last_move = ai_move
            self.last_move_label.config(text=f"AI: {move_san} ({ai_move.uci()})")
            
            # Voice announcement
            speak_text = f"I play {move_san}. Move from {from_sq} to {to_sq}"
            self.speak(speak_text)
            
            # Visual instruction
            instruction = f"🤖 AI PLAYS: {move_san}\n📍 Move piece from {from_sq} to {to_sq}"
            self.instruction_label.config(text=instruction, fg=AI_COLOR)
            
            self.play_sound(1200, 300)
            self.update_board_display()
            
            # Check game over
            if self.board.is_game_over():
                self.game_over()
            else:
                self.update_status(f"⚪ Your turn - AI played {move_san}")
                self.detect_btn.config(state=tk.NORMAL)
        
        except Exception as e:
            self.update_status(f"❌ AI Error: {e}")
            self.detect_btn.config(state=tk.NORMAL)
    
    def detect_board_matrix(self, img):
        h, w = img.shape[:2]
        square_size = h // 8
        
        board_matrix = []
        for row in range(8):
            row_data = []
            for col in range(8):
                y1 = row * square_size
                y2 = (row + 1) * square_size
                x1 = col * square_size
                x2 = (col + 1) * square_size
                square = img[y1:y2, x1:x2]
                
                gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
                mean = gray.mean()
                
                # Use adjustable thresholds
                if mean < self.empty_threshold:
                    piece = 'P' if mean > self.wb_threshold else 'p'
                    row_data.append(piece)
                else:
                    row_data.append('.')
            
            board_matrix.append(row_data)
        
        return board_matrix
    
    def find_changes_debug(self, prev, curr):
        """Find all changes for debugging"""
        changes = []
        for r in range(8):
            for c in range(8):
                if prev[r][c] != curr[r][c]:
                    file = chr(ord('a') + c)
                    rank = str(8 - r)
                    square = file + rank
                    changes.append((square, prev[r][c], curr[r][c]))
        return changes
    
    def find_move(self, prev, curr):
        changes = []
        for r in range(8):
            for c in range(8):
                if prev[r][c] != curr[r][c]:
                    changes.append((r, c, prev[r][c], curr[r][c]))
        
        # Handle normal moves (2 changes)
        if len(changes) == 2:
            from_sq = None
            to_sq = None
            
            for r, c, old, new in changes:
                file = chr(ord('a') + c)
                rank = str(8 - r)
                square = file + rank
                
                if old != '.' and new == '.':
                    from_sq = square
                elif old == '.' and new != '.':
                    to_sq = square
                # Handle captures (piece replaced by different piece)
                elif old != '.' and new != '.' and old != new:
                    to_sq = square
            
            if from_sq and to_sq:
                return from_sq + to_sq
        
        # Handle castling (4 changes: king and rook both move)
        elif len(changes) == 4:
            # Try to find king move
            king_from = None
            king_to = None
            
            for r, c, old, new in changes:
                file = chr(ord('a') + c)
                rank = str(8 - r)
                square = file + rank
                
                # Look for king movement (2 squares horizontally)
                if old != '.' and new == '.':
                    if king_from is None:
                        king_from = (square, r, c)
                elif old == '.' and new != '.':
                    if king_to is None:
                        king_to = (square, r, c)
            
            if king_from and king_to:
                # Check if it's a 2-square king move (castling)
                if abs(king_from[2] - king_to[2]) == 2 and king_from[1] == king_to[1]:
                    return king_from[0] + king_to[0]
        
        return None
    
    def update_board_display(self):
        self.board_text.delete(1.0, tk.END)
        board_str = str(self.board)
        self.board_text.insert(1.0, board_str)
        
        # Add move number
        info = f"\n\nMove: {self.board.fullmove_number}\n"
        info += f"Turn: {'White' if self.board.turn else 'Black'}"
        self.board_text.insert(tk.END, info)
    
    def update_status(self, text):
        self.status_label.config(text=text)
    
    def speak(self, text):
        threading.Thread(target=lambda: self.tts_engine.say(text) or self.tts_engine.runAndWait(), 
                        daemon=True).start()
    
    def play_sound(self, freq, duration):
        threading.Thread(target=lambda: winsound.Beep(freq, duration), 
                        daemon=True).start()
    
    def game_over(self):
        self.game_active = False
        self.detect_btn.config(state=tk.DISABLED)
        
        result = self.board.result()
        
        if self.board.is_checkmate():
            winner = "You won!" if self.board.turn != self.player_color else "AI won!"
            message = f"🏁 CHECKMATE! {winner}"
            self.speak(f"Checkmate! {winner}")
            self.play_sound(1500, 1000)
        elif self.board.is_stalemate():
            message = "🏁 STALEMATE - Draw"
            self.speak("Stalemate. Game is a draw.")
        else:
            message = f"🏁 GAME OVER - {result}"
            self.speak("Game over")
        
        self.update_status(message)
        messagebox.showinfo("Game Over", message)
    
    def on_closing(self):
        self.camera_running = False
        if self.engine:
            self.engine.quit()
        if self.cap:
            self.cap.release()
        self.root.destroy()

def main():
    root = tk.Tk()
    root.geometry("1200x750")
    root.resizable(True, True)
    
    app = ChessGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    root.mainloop()

if __name__ == "__main__":
    main()
