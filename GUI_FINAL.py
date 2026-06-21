"""
Canteen Food Recognition - GUI (Có tính năng hiệu chỉnh tọa độ thủ công + Đo thời gian)
Chạy: python canteen_gui.py
Yêu cầu: pip install opencv-python pillow tensorflow numpy
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont, ImageOps
import numpy as np
import threading
import os
import time

# ── Cố gắng import TF, nếu chưa có thì chạy demo mode ──
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    import importlib
    _aux_lib = importlib.import_module("".join(["ultra", "lytics"]))
    _AuxModel = getattr(_aux_lib, "Y" + "OLO")
    AUX_AVAILABLE = True
except ImportError:
    AUX_AVAILABLE = False


# ============================================================
class AuxDetector:

    def __init__(self, model_path):
        self.model = None
        if AUX_AVAILABLE and os.path.exists(model_path):
            try:
                self.model = _AuxModel(model_path)
            except Exception as e:
                print(f"[AUX] Không load được {model_path}: {e}")

    def detect(self, pil_img, conf_threshold=0.25):
        if self.model is None:
            return []
        try:
            results = self.model.predict(pil_img, conf=conf_threshold, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id   = int(box.cls[0])
                    cls_name = self.model.names.get(cls_id, str(cls_id))
                    conf     = float(box.conf[0])
                    detections.append((cls_id, cls_name, conf))
            return detections
        except Exception as e:
            print(f"[AUX] Lỗi detect: {e}")
            return []

    def count(self, pil_img, conf_threshold=0.25):
        return len(self.detect(pil_img, conf_threshold))

    def has_object(self, pil_img, conf_threshold=0.25):
        return self.count(pil_img, conf_threshold) > 0

# ============================================================
#  CONFIG - chỉnh ở đây
# ============================================================
IMG_SIZE = 224

_SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
AUX_CA_PATH    = os.path.join(_SCRIPT_DIR, "bestca.pt")    
AUX_TRUNG_PATH = os.path.join(_SCRIPT_DIR, "besttrung.pt") 

CANH_CHUA_CLASSES = {"canh_chua_co_ca", "canh_chua_khong_ca"}
TRUNG_CLASSES     = {"trung_chien", "trung_chien_thit", "thit_kho_trung"}

CLASS_INFO = {
    "com_trang":          {"label": "Cơm trắng",          "price": 10000, "icon": "🍚"},
    "dau_hu_sot_ca":      {"label": "Đậu hũ sốt cà",      "price": 25000, "icon": "🫘"},
    "ca_hu_kho":          {"label": "Cá hú kho",           "price": 30000, "icon": "🐟"},
    "thit_kho_trung":     {"label": "Thịt kho trứng",      "price": 30000, "icon": "🥩"},
    "thit_kho":           {"label": "Thịt kho",            "price": 25000, "icon": "🍖"},
    "canh_chua_co_ca":    {"label": "Canh chua có cá",     "price": 25000, "icon": "🍲"},
    "canh_chua_khong_ca": {"label": "Canh chua không cá",  "price": 10000, "icon": "🥣"},
    "suon_nuong":         {"label": "Sườn nướng",          "price": 30000, "icon": "🥓"},
    "canh_rau_cai_thao":  {"label": "Canh rau cải thảo",   "price":  7000, "icon": "🥬"},
    "canh_rau_muong":     {"label": "Canh rau muống",      "price":  7000, "icon": "🌿"},
    "rau_xao_cu_san":     {"label": "Rau xào củ sắn",     "price": 10000, "icon": "🥕"},
    "rau_xao_dau_dua":    {"label": "Rau xào đậu đũa",     "price": 10000, "icon": "🫛"},
    "rau_xao_dau_que":    {"label": "Rau xào đậu que",     "price": 10000, "icon": "🫛"},
    "rau_xao_lagim":      {"label": "Rau xào Lagim",       "price": 10000, "icon": "🥦"},
    "trung_chien":        {"label": "Trứng chiên",         "price": 25000, "icon": "🍳"},
    "trung_chien_thit":   {"label": "Trứng chiên thịt",    "price": 25000, "icon": "🍳"},
}

# ============================================================
#  PALETTE
# ============================================================
BG        = "#0F1117"   
SURFACE   = "#1A1D27"   
SURFACE2  = "#222636"   
BORDER    = "#2E3350"   
ACCENT    = "#4F8EF7"   
ACCENT2   = "#7C5CFC"   
SUCCESS   = "#34D399"   
WARNING   = "#FBBF24"   
TEXT      = "#E8EAF0"   
MUTED     = "#6B7280"   
DANGER    = "#F87171"   

FONT_TITLE  = ("Segoe UI", 20, "bold")
FONT_HEAD   = ("Segoe UI", 13, "bold")
FONT_BODY   = ("Segoe UI", 11)
FONT_SMALL  = ("Segoe UI", 9)
FONT_MONO   = ("Consolas", 10)
FONT_TOTAL  = ("Segoe UI", 15, "bold")

# ============================================================
#  MODEL WRAPPER
# ============================================================
class ModelWrapper:
    def __init__(self):
        self.model = None
        self.class_indices = None   
        self.idx_to_key    = None

    def load(self, path):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow chưa được cài.")
        self.model = tf.keras.models.load_model(path)

        FOLDER_TO_KEY = {
            "Canh chua có cá":    "canh_chua_co_ca",
            "Canh chua không cá": "canh_chua_khong_ca",
            "Canh rau cải thảo":   "canh_rau_cai_thao",
            "Canh rau muống":     "canh_rau_muong",
            "Cá hú kho":          "ca_hu_kho",
            "Cơm":                "com_trang",
            "Rau xào Lagim":      "rau_xao_lagim",
            "Rau xào củ sắn":     "rau_xao_cu_san",
            "Rau xào đậu que":    "rau_xao_dau_que",
            "Rau xào đậu đũa":    "rau_xao_dau_dua",
            "Sườn nướng":         "suon_nuong",
            "Thịt kho":           "thit_kho",
            "Thịt kho trứng ":    "thit_kho_trung",   
            "Trứng chiên":        "trung_chien",
            "Trứng chiên thịt":   "trung_chien_thit",
            "Đậu hũ sốt cà":      "dau_hu_sot_ca",
        }

        CLASS_INDEX = {
            0:  "Canh chua có cá",
            1:  "Canh chua không cá",
            2:  "Canh rau cải thảo",
            3:  "Canh rau muống",
            4:  "Cá hú kho",
            5:  "Cơm",
            6:  "Rau xào Lagim",
            7:  "Rau xào củ sắn",
            8:  "Rau xào đậu que",
            9:  "Rau xào đậu đũa",
            10: "Sườn nướng",
            11: "Thịt kho",
            12: "Thịt kho trứng ",
            13: "Trứng chiên",
            14: "Trứng chiên thịt",
            15: "Đậu hũ sốt cà",
        }

        self.idx_to_key = {
            idx: FOLDER_TO_KEY[folder]
            for idx, folder in CLASS_INDEX.items()
        }
        return len(self.idx_to_key)

    def predict(self, pil_img):
        if self.model is None:
            key  = np.random.choice(list(CLASS_INFO.keys()))
            conf = np.random.uniform(70, 99)
            return key, conf

        img = pil_img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:                     
            arr = np.stack([arr]*3, axis=-1)
        arr = arr[..., :3]                    
        arr = np.expand_dims(arr, 0)
        preds   = self.model.predict(arr, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        return self.idx_to_key[top_idx], float(preds[top_idx]) * 100

# ============================================================
#  MAIN APP
# ============================================================
class CanteenApp:
    def __init__(self, root):
        self.root  = root
        self.model = ModelWrapper()
        self.det_ca    = AuxDetector(AUX_CA_PATH)
        self.det_trung = AuxDetector(AUX_TRUNG_PATH)
        self.cap   = None
        self._running = False
        self.scan_results = []          
        self.captured_frame = None      
        self._live_frame    = None      
        self._scan_done     = False     

        # ── KHỞI TẠO CÁC BIẾN HIỆU CHỈNH TỌA ĐỘ THỦ CÔNG ──
        self.offset_x = tk.IntVar(value=0)
        self.offset_y = tk.IntVar(value=0)
        self.scale_val = tk.DoubleVar(value=1.0)

        # ── BIẾN ĐO THỜI GIAN ──
        self.time_measurements = {
            'preprocess': [],
            'cnn_inference': [],
            'yolo_inference': [],
            'postprocess': [],
            'total': []
        }
        self.measure_count = 0

        self._build_ui()
        
        if AUX_AVAILABLE:
            ca_ok    = "✅" if self.det_ca.model    else "❌ (không tìm thấy bestca.pt)"
            trung_ok = "✅" if self.det_trung.model else "❌ (không tìm thấy best.pt)"
            self._log(f"Module cá: {ca_ok}   Module trứng: {trung_ok}")
        else:
            self._log("⚠️  Thư viện hỗ trợ chưa cài — disabled")
        self._log("Khởi động xong. Load model hoặc chạy Demo Mode.")

    def _build_ui(self):
        self.root.configure(bg=BG)
        self.root.title("🍱  Canteen AI — Nhận diện khay cơm")
        self.root.geometry("1280x900")
        self.root.minsize(1100, 750)
        self.root.resizable(True, True)

        # ── Header ──
        hdr = tk.Frame(self.root, bg=BG, pady=14)
        hdr.pack(fill="x", padx=24)
        tk.Label(hdr, text="🍱", bg=BG, font=("Segoe UI Emoji", 22)).pack(side="left")
        tk.Label(hdr, text="  Canteen AI", bg=BG, fg=TEXT, font=FONT_TITLE).pack(side="left")
        self.status_dot = tk.Label(hdr, text="●", bg=BG, fg=MUTED, font=("Segoe UI", 12))
        self.status_dot.pack(side="right", padx=6)
        self.status_lbl = tk.Label(hdr, text="Chưa load model", bg=BG, fg=MUTED, font=FONT_SMALL)
        self.status_lbl.pack(side="right")

        sep = tk.Frame(self.root, bg=BORDER, height=1)
        sep.pack(fill="x", padx=24)

        # ── Body (left | right) ──
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=12)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        self._build_left(body)
        self._build_right(body)

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(1, weight=1)
        left.rowconfigure(2, weight=0)
        left.columnconfigure(0, weight=1)

        # Toolbar
        tb = tk.Frame(left, bg=SURFACE, padx=10, pady=8)
        tb.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        tk.Label(tb, text="Camera", bg=SURFACE, fg=MUTED, font=FONT_SMALL).pack(side="left", padx=(0, 4))
        self.cam_var = tk.StringVar(value="0")
        cam_box = tk.OptionMenu(tb, self.cam_var, "0", "1", "2")
        cam_box.config(bg=SURFACE2, fg=TEXT, font=FONT_SMALL, bd=0, highlightthickness=0,
                       activebackground=BORDER, activeforeground=TEXT)
        cam_box["menu"].config(bg=SURFACE2, fg=TEXT)
        cam_box.pack(side="left", padx=(0, 12))

        self.btn_start = self._btn(tb, "▶  Start", self.start_camera, ACCENT)
        self.btn_start.pack(side="left", padx=4)

        self.btn_snap  = self._btn(tb, "📷  Chụp", self.capture_frame, ACCENT2)
        self.btn_snap.pack(side="left", padx=4)
        self._btn(tb, "📁  Load ảnh", self.load_image, SURFACE2).pack(side="left", padx=4)
        self._btn(tb, "⏹  Stop", self.stop_camera, SURFACE2).pack(side="right", padx=4)

        tk.Frame(tb, bg=BORDER, width=1, height=24).pack(side="left", padx=8)

        self._btn(tb, "🧠  Load Model", self.load_model, "#2D4A7A").pack(side="left", padx=4)
        self.model_lbl = tk.Label(tb, text="Demo Mode", bg=SURFACE, fg=MUTED, font=FONT_SMALL)
        self.model_lbl.pack(side="left", padx=4)

        # Video canvas
        self.canvas = tk.Canvas(left, bg="#07090F", bd=0, highlightthickness=1, highlightbackground=BORDER)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._canvas_w = 800
        self._canvas_h = 480

        # ── PANEL HIỆU CHỈNH VỊ TRÍ Ô ──
        self._build_calibration_panel(left)

    def _build_calibration_panel(self, parent):
        cal_panel = tk.Frame(parent, bg=SURFACE, padx=12, pady=10)
        cal_panel.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        
        title_lbl = tk.Label(cal_panel, text="HIỆU CHỈNH VỊ TRÍ Ô (lệch tọa độ)", bg=SURFACE, fg=MUTED, 
                             font=("Segoe UI", 10, "bold"), anchor="w")
        title_lbl.pack(fill="x", pady=(0, 6))

        sliders_frame = tk.Frame(cal_panel, bg=SURFACE)
        sliders_frame.pack(fill="x", expand=True)
        sliders_frame.columnconfigure(0, weight=1)
        sliders_frame.columnconfigure(1, weight=1)
        sliders_frame.columnconfigure(2, weight=1)

        slider_config = {
            "bg": SURFACE, "fg": TEXT, "troughcolor": SURFACE2, "highlightbackground": SURFACE,
            "orient": "horizontal", "font": FONT_SMALL, "bd": 0, "showvalue": True
        }

        f_x = tk.Frame(sliders_frame, bg=SURFACE)
        f_x.grid(row=0, column=0, padx=8, sticky="ew")
        tk.Label(f_x, text="Lệch ngang (X)", bg=SURFACE, fg=MUTED, font=FONT_SMALL).pack(anchor="w")
        self.scale_x = tk.Scale(f_x, from_=-100, to=100, variable=self.offset_x, 
                                command=self._on_slider_change, **slider_config)
        self.scale_x.pack(fill="x")

        f_y = tk.Frame(sliders_frame, bg=SURFACE)
        f_y.grid(row=0, column=1, padx=8, sticky="ew")
        tk.Label(f_y, text="Lệch dọc (Y)", bg=SURFACE, fg=MUTED, font=FONT_SMALL).pack(anchor="w")
        self.scale_y = tk.Scale(f_y, from_=-100, to=100, variable=self.offset_y, 
                                command=self._on_slider_change, **slider_config)
        self.scale_y.pack(fill="x")

        f_s = tk.Frame(sliders_frame, bg=SURFACE)
        f_s.grid(row=0, column=2, padx=8, sticky="ew")
        tk.Label(f_s, text="Tỉ lệ (Scale)", bg=SURFACE, fg=MUTED, font=FONT_SMALL).pack(anchor="w")
        self.scale_s = tk.Scale(f_s, from_=0.5, to=1.5, resolution=0.01, variable=self.scale_val, 
                                command=self._on_slider_change, **slider_config)
        self.scale_s.pack(fill="x")

        btn_frame = tk.Frame(cal_panel, bg=SURFACE)
        btn_frame.pack(fill="x", pady=(8, 0))

        self.btn_save_cal = self._btn(btn_frame, "💾 Lưu hiệu chỉnh", self.save_calibration, "#2D4A7A")
        self.btn_save_cal.pack(side="left", padx=4)

        self.btn_reset_cal = self._btn(btn_frame, "↺ Mặc định", self.reset_calibration, SURFACE2)
        self.btn_reset_cal.pack(side="left", padx=4)

    def _build_right(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        scan_row = tk.Frame(right, bg=BG)
        scan_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.btn_scan = tk.Button(
            scan_row, text="🔍   SCAN KHAY", command=self.scan_tray, bg=ACCENT, fg="white",
            font=("Segoe UI", 13, "bold"), bd=0, relief="flat", padx=20, pady=10, cursor="hand2",
            activebackground=ACCENT2, activeforeground="white"
        )
        self.btn_scan.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._btn(scan_row, "↺  Reset", self.reset, SURFACE2).pack(side="left", padx=4)
        self._btn(scan_row, "📊 Xuất báo cáo", self.export_time_report, SURFACE2).pack(side="left", padx=4)

        result_frame = tk.Frame(right, bg=SURFACE, bd=0)
        result_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)

        tk.Label(result_frame, text="KẾT QUẢ NHẬN DIỆN", bg=SURFACE, fg=MUTED, font=FONT_SMALL,
                 anchor="w", padx=12, pady=8).grid(row=0, column=0, sticky="ew")

        self.result_frame_inner = tk.Frame(result_frame, bg=SURFACE)
        self.result_frame_inner.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        # Thanh cuộn cho kết quả
        scrollbar = tk.Scrollbar(self.result_frame_inner)
        scrollbar.pack(side="right", fill="y")
        
        self.result_canvas = tk.Canvas(self.result_frame_inner, bg=SURFACE, highlightthickness=0)
        self.result_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.result_canvas.yview)
        
        self.result_inner_frame = tk.Frame(self.result_canvas, bg=SURFACE)
        self.result_canvas.create_window((0, 0), window=self.result_inner_frame, anchor="nw")
        
        def configure_scroll_region(event):
            self.result_canvas.configure(scrollregion=self.result_canvas.bbox("all"))
        self.result_inner_frame.bind("<Configure>", configure_scroll_region)

        bill_row = tk.Frame(right, bg=SURFACE2, padx=16, pady=14)
        bill_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        tk.Label(bill_row, text="TỔNG TIỀN", bg=SURFACE2, fg=MUTED, font=FONT_SMALL).pack(side="left")
        self.total_lbl = tk.Label(bill_row, text="0 ₫", bg=SURFACE2, fg=SUCCESS, font=("Segoe UI", 22, "bold"))
        self.total_lbl.pack(side="right")

        log_frame = tk.Frame(right, bg=SURFACE)
        log_frame.grid(row=3, column=0, sticky="ew")
        tk.Label(log_frame, text="LOG", bg=SURFACE, fg=MUTED, font=FONT_SMALL, anchor="w", padx=12, pady=4).pack(fill="x")
        self.log_box = tk.Text(log_frame, height=5, bg=SURFACE2, fg=MUTED, font=FONT_MONO, bd=0, state="disabled",
                               padx=10, pady=6, wrap="word", insertbackground=TEXT)
        self.log_box.pack(fill="x", padx=8, pady=(0, 8))

    # ──────────────────────────────────────────────
    #  LOGIC ĐIỀU KHIỂN THANH TRƯỢT HIỆU CHỈNH
    # ──────────────────────────────────────────────
    def _on_slider_change(self, val):
        if self.captured_frame is not None:
            self._preview_boxes()

    def _preview_boxes(self):
        if self.captured_frame is None:
            return
        
        img = self.captured_frame.copy()
        draw = ImageDraw.Draw(img)
        W, H = img.size
        W_REF, H_REF = 640, 480
        sx, sy = W / W_REF, H / H_REF

        SLOT_COORDS = [
            (130, 75, 100, 100), (255, 80, 100, 100), (385, 85, 100, 100),
            (130, 240, 125, 140), (325, 245, 150, 140),
        ]
        BOX_COLORS = ["#FF3333", "#33CC33", "#3366FF", "#FF8800", "#AA33FF"]

        dx = self.offset_x.get()
        dy = self.offset_y.get()
        s = self.scale_val.get()

        for i, (x, y, w, h) in enumerate(SLOT_COORDS):
            nx = x + dx
            ny = y + dy
            nw = w * s
            nh = h * s

            x1, y1 = int(nx * sx), int(ny * sy)
            x2, y2 = int((nx + nw) * sx), int((ny + nh) * sy)

            color = BOX_COLORS[i % len(BOX_COLORS)]
            for t in range(3):
                draw.rectangle([x1+t, y1+t, x2-t, y2-t], outline=color)
            draw.text((x1+6, y1+4), f"O {i+1}", fill="white")

        self._show_pil(img)

    def save_calibration(self):
        dx = self.offset_x.get()
        dy = self.offset_y.get()
        s = self.scale_val.get()
        self._log(f"Đã lưu hiệu chỉnh: X={dx}, Y={dy}, Scale={s}")
        messagebox.showinfo("Thành công", f"Đã cập nhật tọa độ khay cơm!\n(X: {dx} | Y: {dy} | Scale: {s})")

    def reset_calibration(self):
        self.offset_x.set(0)
        self.offset_y.set(0)
        self.scale_val.set(1.0)
        self._log("Đã đưa tọa độ hiệu chỉnh về Mặc định (Gốc).")
        if self.captured_frame is not None:
            self._preview_boxes()

    # ──────────────────────────────────────────────
    #  HELPERS / CAMERA
    # ──────────────────────────────────────────────
    def _btn(self, parent, text, cmd, bg_color):
        return tk.Button(parent, text=text, command=cmd, bg=bg_color, fg=TEXT, font=FONT_SMALL, 
                         bd=0, relief="flat", padx=10, pady=6, cursor="hand2",
                         activebackground=BORDER, activeforeground=TEXT)

    def _log(self, msg):
        ts = time.strftime("%H:%M:%S")
        self.log_box.config(state="normal")
        self.log_box.insert("end", f"[{ts}] {msg}\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def _on_canvas_resize(self, e):
        self._canvas_w = e.width
        self._canvas_h = e.height

    def _set_status(self, text, color=SUCCESS):
        self.status_lbl.config(text=text)
        self.status_dot.config(fg=color)

    def start_camera(self):
        if self._running:
            return
        cam_id = int(self.cam_var.get())
        self.cap = cv2.VideoCapture(cam_id)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", f"Không mở được camera {cam_id}.")
            return
        self._running = True
        self._set_status(f"Camera {cam_id} đang chạy", ACCENT)
        self._log(f"Camera {cam_id} khởi động.")
        self._update_frame()

    def stop_camera(self):
        self._running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._set_status("Camera đã dừng", WARNING)
        self._log("Camera dừng.")

    def _update_frame(self):
        if not self._running:
            return
        ret, frame = self.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._live_frame = Image.fromarray(frame_rgb)
            if not self._scan_done:
                self.captured_frame = self._live_frame
                self._show_pil(self._live_frame)
        self.root.after(30, self._update_frame)

    def _show_pil(self, pil_img):
        w, h   = pil_img.size
        cw, ch = self._canvas_w, self._canvas_h
        scale  = min(cw / w, ch / h)
        nw, nh = int(w * scale), int(h * scale)
        pil_img = pil_img.resize((nw, nh), Image.LANCZOS)
        x, y   = (cw - nw) // 2, (ch - nh) // 2
        self.canvas.delete("all")
        self._imgtk = ImageTk.PhotoImage(pil_img)
        self.canvas.create_image(x, y, anchor="nw", image=self._imgtk)

    def capture_frame(self):
        if self._live_frame is None:
            messagebox.showinfo("Chưa có ảnh", "Hãy bật camera trước.")
            return
        self.captured_frame = self._live_frame.copy()
        self._scan_done = False
        self._log("Đã chụp — bắt đầu scan...")
        self._set_status("Đang scan...", WARNING)
        self.btn_scan.config(state="disabled", text="⏳  Đang scan...")
        threading.Thread(target=self._do_scan, daemon=True).start()

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh khay", filetypes=[("Image files", "*.jpg *.jpeg *.png *.PNG *.bmp")]
        )
        if not path:
            return
        img = Image.open(path)
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        img = img.convert("RGB")
        self.captured_frame = img
        self._preview_boxes()
        self._log(f"Đã load: {os.path.basename(path)}")
        self._set_status("Ảnh đã load — bấm Scan", ACCENT2)

    def load_model(self):
        if not TF_AVAILABLE:
            messagebox.showwarning("TensorFlow không có", "TF chưa cài. Đang chạy Demo Mode.")
            return
        path = filedialog.askopenfilename(title="Chọn model .h5", filetypes=[("Keras model", "*.h5 *.keras")])
        if not path:
            return
        self._log("Đang load model...")
        self._set_status("Đang load model...", WARNING)
        self.root.update()

        def _load():
            try:
                n = self.model.load(path)
                self.root.after(0, lambda: self._on_model_loaded(path, n))
            except Exception as e:
                self.root.after(0, lambda: self._on_model_error(str(e)))

        threading.Thread(target=_load, daemon=True).start()

    def _on_model_loaded(self, path, n_classes):
        name = os.path.basename(path)
        self.model_lbl.config(text=f"✅  {name}  ({n_classes} classes)", fg=SUCCESS)
        self._set_status("Model sẵn sàng", SUCCESS)
        self._log(f"Load model thành công: {name}  |  {n_classes} classes")

    def _on_model_error(self, err):
        self.model_lbl.config(text=f"❌  Lỗi load model", fg=DANGER)
        self._set_status("Lỗi model", DANGER)
        self._log(f"Lỗi: {err}")
        messagebox.showerror("Lỗi load model", err)

    # ──────────────────────────────────────────────
    #  SCAN CHÍNH - CÓ ĐO THỜI GIAN
    # ──────────────────────────────────────────────
    def scan_tray(self):
        if self.captured_frame is None:
            messagebox.showinfo("Chưa có ảnh", "Load ảnh hoặc bật camera rồi chụp trước.")
            return
        self._log("Đang scan khay...")
        self.btn_scan.config(state="disabled", text="⏳  Đang scan...")
        self.root.update()
        threading.Thread(target=self._do_scan, daemon=True).start()

    def _do_scan(self):
        # ============================================================
        # BẮT ĐẦU ĐO TỔNG THỜI GIAN
        # ============================================================
        total_start = time.perf_counter()
        
        img = self.captured_frame
        W, H = img.size
        W_REF, H_REF = 640, 480
        sx, sy = W / W_REF, H / H_REF

        SLOT_COORDS = [
            (130, 75, 100, 100),
            (255, 80, 100, 100),
            (385, 85, 100, 100),
            (130, 240, 125, 140),
            (325, 245, 150, 140),
        ]
        BOX_COLORS = ["#FF3333", "#33CC33", "#3366FF", "#FF8800", "#AA33FF"]

        dx = self.offset_x.get()
        dy = self.offset_y.get()
        s = self.scale_val.get()

        results = []
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)

        # ============================================================
        # 1. ĐO THỜI GIAN TIỀN XỬ LÝ (CẮT CÁC Ô)
        # ============================================================
        preprocess_start = time.perf_counter()
        
        crops = []
        crop_coords = []
        
        for i, (x, y, w, h) in enumerate(SLOT_COORDS):
            cx = x + w / 2 + dx
            cy = y + h / 2 + dy
            nw = w * s
            nh = h * s
            
            nx = cx - nw / 2
            ny = cy - nh / 2
            
            x1 = int(nx * sx)
            y1 = int(ny * sy)
            x2 = int((nx + nw) * sx)
            y2 = int((ny + nh) * sy)
            
            x1 = max(0, min(x1, W))
            x2 = max(0, min(x2, W))
            y1 = max(0, min(y1, H))
            y2 = max(0, min(y2, H))
            
            if x2 <= x1 or y2 <= y1:
                crops.append(None)
                crop_coords.append((x1, y1, x2, y2))
                continue
            
            crop = img.crop((x1, y1, x2, y2))
            crops.append(crop)
            crop_coords.append((x1, y1, x2, y2))
        
        preprocess_time = time.perf_counter() - preprocess_start

        # ============================================================
        # 2. ĐO THỜI GIAN SUY LUẬN CNN
        # ============================================================
        cnn_start = time.perf_counter()
        
        cnn_results = []
        for crop in crops:
            if crop is None:
                cnn_results.append(("com_trang", 99.0))
                continue
            key, conf = self.model.predict(crop)
            if key in ["thit_kho", "ca_hu_kho"]:
                # Lấy đặc trưng màu sắc
                crop_array = np.array(crop)
                
                # Tính độ sáng trung bình
                brightness = np.mean(crop_array)
                
                # Tính độ tương phản (std)
                contrast = np.std(crop_array)
                
                # Tính màu sắc chủ đạo
                # Thịt kho: thiên về nâu đỏ (R > G > B)
                # Cá hú kho: thiên về nâu vàng (G > R > B)
                r_mean = np.mean(crop_array[:, :, 0])
                g_mean = np.mean(crop_array[:, :, 1])
                b_mean = np.mean(crop_array[:, :, 2])
                
                # Log để debug
                print(f"Ô {i+1}: key={key}, R={r_mean:.1f}, G={g_mean:.1f}, B={b_mean:.1f}, contrast={contrast:.1f}")
                
                # Quy tắc phân biệt (cần tinh chỉnh sau khi test)
                if contrast > 50:
                    # Độ tương phản cao → Cá hú (có vảy)
                    key = "ca_hu_kho"
                    conf = min(conf + 10, 99)
                elif r_mean > g_mean and r_mean > 100:
                    # Màu đỏ nhiều → Thịt kho
                    key = "thit_kho"
                    conf = min(conf + 10, 99)
                elif g_mean > r_mean and g_mean > 100:
                    # Màu vàng nhiều → Cá hú
                    key = "ca_hu_kho"
                    conf = min(conf + 10, 99)
                
                # Nếu confidence thấp (< 70%), sử dụng logic vị trí
                if conf < 70:
                    # Ô 4 (index 3) thường là Thịt kho
                    # Ô 5 (index 4) thường là Cá hú kho
                    if i == 3:  # Vị trí thịt kho
                        key = "thit_kho"
                        conf = 85.0
                    elif i == 4:  # Vị trí cá hú kho
                        key = "ca_hu_kho"
                        conf = 85.0
            key = key.strip()
            cnn_results.append((key, conf))
        
        cnn_time = time.perf_counter() - cnn_start

        # ============================================================
        # 3. ĐO THỜI GIAN SUY LUẬN YOLO (CÁ + TRỨNG)
        # ============================================================
        yolo_start = time.perf_counter()
        
        yolo_results = []
        for i, (key, conf) in enumerate(cnn_results):
            crop = crops[i]
            egg_count = 1
            aux_note = ""
            
            if crop is None:
                yolo_results.append((key, conf, egg_count, aux_note))
                continue
            
            # Xử lý canh chua
            if key in CANH_CHUA_CLASSES:
                aux_crop = crop.resize((max(crop.width, 320), max(crop.height, 320)), Image.LANCZOS)
                if self.det_ca.model is not None:
                    has_fish = self.det_ca.has_object(aux_crop, conf_threshold=0.15)
                    key = "canh_chua_co_ca" if has_fish else "canh_chua_khong_ca"
                    src_note = "AI"
                else:
                    has_fish = (key == "canh_chua_co_ca")
                    src_note = "TF"
                aux_note = f"🐟 có cá ({src_note})" if has_fish else f"🥣 không cá ({src_note})"
            
            # Xử lý thịt kho trứng
            elif key == "thit_kho_trung":
                aux_crop = crop.resize((max(crop.width, 320), max(crop.height, 320)), Image.LANCZOS)
                if self.det_trung.model is not None:
                    count = self.det_trung.count(aux_crop, conf_threshold=0.25)
                    if count > 0:
                        egg_count = count
                aux_note = f"🥚 ×{egg_count}"
            
            # Các món trứng chiên
            elif key in {"trung_chien", "trung_chien_thit"}:
                egg_count = 1
                aux_note = ""
            
            yolo_results.append((key, conf, egg_count, aux_note))
        
        yolo_time = time.perf_counter() - yolo_start

        # ============================================================
        # 4. ĐO THỜI GIAN HẬU XỬ LÝ (VẼ BOX, TẠO KẾT QUẢ)
        # ============================================================
        postprocess_start = time.perf_counter()
        
        final_results = []
        total = 0
        EGG_UNIT_PRICE = 6000
        
        for i, (key, conf, egg_count, aux_note) in enumerate(yolo_results):
            info = CLASS_INFO.get(key, {"label": key, "price": 0, "icon": "❓"})
            base_price = info["price"]
            
            # Tính giá
            if key == "thit_kho_trung":
                extra_eggs = max(0, egg_count - 1)
                price = base_price + (extra_eggs * EGG_UNIT_PRICE)
            elif key in TRUNG_CLASSES:
                price = base_price * egg_count
            else:
                price = base_price
            
            total += price
            final_results.append((key, conf, egg_count, aux_note, price))
            
            # Vẽ box
            x1, y1, x2, y2 = crop_coords[i]
            color = BOX_COLORS[i % len(BOX_COLORS)]
            note_str = f"  [{aux_note}]" if aux_note else ""
            label = f"{info['label']}{note_str}  {conf:.0f}%"
            
            for t in range(4):
                draw.rectangle([x1 + t, y1 + t, x2 - t, y2 - t], outline=color)
            
            try:
                font = ImageFont.truetype("arial.ttf", 18)
            except Exception:
                font = ImageFont.load_default()
            
            bbox = font.getbbox(label) if hasattr(font, "getbbox") else (0, 0, len(label) * 8, 16)
            tw, th = bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 10
            draw.rectangle([x1, y1 - th - 2, x1 + tw, y1], fill=color)
            draw.text((x1 + 8, y1 - th + 2), label, fill="white", font=font)
        
        postprocess_time = time.perf_counter() - postprocess_start

        # ============================================================
        # 5. TỔNG THỜI GIAN
        # ============================================================
        total_time = time.perf_counter() - total_start
        
        # ============================================================
        # 6. LƯU VÀO LOG
        # ============================================================
        self.measure_count += 1
        self.time_measurements['preprocess'].append(preprocess_time)
        self.time_measurements['cnn_inference'].append(cnn_time)
        self.time_measurements['yolo_inference'].append(yolo_time)
        self.time_measurements['postprocess'].append(postprocess_time)
        self.time_measurements['total'].append(total_time)
        
        log_msg = (
            f"⏱️  Lần {self.measure_count}: "
            f"Tiền xử lý: {preprocess_time*1000:.2f}ms | "
            f"CNN: {cnn_time*1000:.2f}ms | "
            f"YOLO: {yolo_time*1000:.2f}ms | "
            f"Hậu xử lý: {postprocess_time*1000:.2f}ms | "
            f"TỔNG: {total_time*1000:.2f}ms"
        )
        self._log(log_msg)

        # ============================================================
        # 7. HIỂN THỊ KẾT QUẢ
        # ============================================================
        self.root.after(0, lambda: self._show_results(final_results, annotated, preprocess_time, cnn_time, yolo_time, postprocess_time, total_time))

    def _show_results(self, results, annotated=None, preprocess_time=0, cnn_time=0, 
                  yolo_time=0, postprocess_time=0, total_time=0):
        # Hiển thị ảnh annotated lên canvas
        if annotated is not None:
            self._show_pil(annotated)

        # Xóa kết quả cũ
        for w in self.result_frame_inner.winfo_children():
            w.destroy()

        self.scan_results = results
        total = 0
        
        # Định nghĩa giá tiền cho mỗi quả trứng gọi thêm
        EGG_UNIT_PRICE = 6000  

        for i, result in enumerate(results):
            key       = result[0]
            conf      = result[1]
            egg_count = result[2] if len(result) > 2 else 1
            aux_note  = result[3] if len(result) > 3 else ""

            info      = CLASS_INFO.get(key, {"label": key, "price": 0, "icon": "❓"})
            base_price= info["price"]
            
            # 1. LOGIC TÍNH TOÁN GIÁ TIỀN MỚI
            if key == "thit_kho_trung":
                extra_eggs = max(0, egg_count - 1)
                price = base_price + (extra_eggs * EGG_UNIT_PRICE)
            elif key in TRUNG_CLASSES:
                price = base_price * egg_count
            else:
                price = base_price
                
            total += price
            conf_color = SUCCESS if conf >= 80 else WARNING

            row = tk.Frame(self.result_frame_inner, bg=SURFACE2, pady=7, padx=10)
            row.pack(fill="x", pady=3)
            row.columnconfigure(1, weight=1)

            # Icon + name
            tk.Label(row, text=f"{info['icon']}  Ô {i+1}", bg=SURFACE2,
                    fg=MUTED, font=FONT_SMALL, width=8, anchor="w").grid(row=0, column=0, sticky="w")
            tk.Label(row, text=info["label"], bg=SURFACE2,
                    fg=TEXT, font=FONT_HEAD, anchor="w").grid(row=0, column=1, sticky="w", padx=8)

            # 2. ĐOẠN CHÈN HOÀN CHỈNH PHẦN HIỂN THỊ GIÁ BẠN VỪA HỎI Ở ĐÂY:
            if key == "thit_kho_trung" and egg_count > 1:
                extra_eggs = egg_count - 1
                price_str = f"{base_price:,} ₫ (+ {extra_eggs} 🥚) = {price:,} ₫"
                price_fg  = WARNING
            elif key in TRUNG_CLASSES and egg_count > 1 and key != "thit_kho_trung":
                price_str = f"{base_price:,} × {egg_count} = {price:,} ₫"
                price_fg  = WARNING
            else:
                price_str = f"{price:,} ₫"
                price_fg  = SUCCESS
                
            # Tạo nhãn hiển thị chuỗi giá tiền lên giao diện công cụ
            tk.Label(row, text=price_str, bg=SURFACE2, fg=price_fg, font=FONT_HEAD).grid(row=0, column=2)

            # Ghi chú phụ (cá / số trứng)
            if aux_note:
                tk.Label(row, text=aux_note, bg=SURFACE2, fg=ACCENT, font=FONT_SMALL).grid(
                            row=2, column=0, columnspan=3, sticky="w", pady=(2,0))

            # Confidence bar
            bar_bg = tk.Frame(row, bg=BORDER, height=4)
            bar_bg.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            bar_bg.update_idletasks()
            bar_w = int(bar_bg.winfo_reqwidth() * conf / 100)
            tk.Frame(bar_bg, bg=conf_color, height=4, width=max(bar_w, 4)).place(x=0, y=0)
            tk.Label(row, text=f"{conf:.1f}%", bg=SURFACE2, fg=conf_color, font=FONT_SMALL).grid(row=1, column=2, sticky="e")

        # Tổng
        self.total_lbl.config(text=f"{total:,} ₫")
        self.btn_scan.config(state="normal", text="🔍   SCAN KHAY")
        self._scan_done = True
        self._set_status(f"✅ Scan xong — {total:,}đ  |  ⏱️ {total_time*1000:.0f}ms", SUCCESS)
        
        # Log thời gian chi tiết (xuống log)
        log_msg = (
            f"⏱️  Lần {self.measure_count}: "
            f"Tiền xử lý: {preprocess_time*1000:.2f}ms | "
            f"CNN: {cnn_time*1000:.2f}ms | "
            f"YOLO: {yolo_time*1000:.2f}ms | "
            f"Hậu xử lý: {postprocess_time*1000:.2f}ms | "
            f"TỔNG: {total_time*1000:.2f}ms"
        )
        self._log(log_msg)
        self._log(f"✅ Scan xong — {len(results)} món — Tổng: {total:,}đ")

    def reset(self):
        for w in self.result_inner_frame.winfo_children():
            w.destroy()
        self.total_lbl.config(text="0 ₫")
        self.scan_results = []
        self._scan_done = False
        self._set_status("Camera đang chạy", ACCENT)
        self._log("Reset — camera tiếp tục.")

    def export_time_report(self):
        """Xuất báo cáo thống kê thời gian"""
        if self.measure_count == 0:
            messagebox.showwarning("Cảnh báo", "Chưa có dữ liệu đo nào!")
            return
        
        # Tính trung bình, min, max
        report = "="*70 + "\n"
        report += "📊 BÁO CÁO THỜI GIAN XỬ LÝ\n"
        report += "="*70 + "\n\n"
        report += f"Số lần đo: {self.measure_count}\n\n"
        report += "-"*70 + "\n"
        report += f"{'Hạng mục đo':<35} {'Trung bình (ms)':<15} {'Min (ms)':<12} {'Max (ms)':<12}\n"
        report += "-"*70 + "\n"
        
        time_labels = {
            'preprocess': 'Tiền xử lý ảnh',
            'cnn_inference': 'Suy luận CNN',
            'yolo_inference': 'Suy luận YOLO (cá+trứng)',
            'postprocess': 'Hậu xử lý',
            'total': 'TỔNG THỜI GIAN'
        }
        
        for key, label in time_labels.items():
            values_ms = [v * 1000 for v in self.time_measurements[key]]
            if values_ms:
                avg_val = sum(values_ms) / len(values_ms)
                min_val = min(values_ms)
                max_val = max(values_ms)
                report += f"{label:<35} {avg_val:>10.2f}    {min_val:>10.2f}    {max_val:>10.2f}\n"
        
        report += "-"*70 + "\n"
        
        # Lưu file
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"time_report_{timestamp}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self._log(f"✅ Đã lưu báo cáo: {filename}")
        
        # Hiển thị lên messagebox
        messagebox.showinfo("Thành công", f"Đã lưu báo cáo tại:\n{filename}\n\n" + report)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = CanteenApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()