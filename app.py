import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import os
import cv2
import torch
import time
import pygame
from gtts import gTTS
from playsound import playsound
from deep_translator import GoogleTranslator
from transformers import BlipProcessor, BlipForConditionalGeneration
from ultralytics import YOLO

# ======================================================================
# PATHS
# ======================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COVER_IMAGE = os.path.join(BASE_DIR, "coverpage.png")

# ======================================================================
# BLIP MODEL (IMAGE CAPTIONING)
# ======================================================================
device = torch.device("cpu")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to(device)

language_map = {
    1: ("Kannada", "kn"),
    2: ("Hindi", "hi"),
    3: ("Tamil", "ta"),
    4: ("Telugu", "te"),
    5: ("French", "fr"),
    6: ("English", "en"),
}

def translate_text_to_speech(text, target_language_code):
    try:
        translation = GoogleTranslator(source="en", target=target_language_code).translate(text)
        tts = gTTS(text=translation, lang=target_language_code)
        tts.save("caption_voice.mp3")
        playsound("caption_voice.mp3")
        os.remove("caption_voice.mp3")
    except Exception as e:
        print("TTS Error:", e)

def generate_caption(image, selected_language_code):
    text_prompt = "You are seeing a"
    inputs = processor(image, text_prompt, return_tensors="pt").to(device)
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    print("Caption:", caption)
    translate_text_to_speech(caption, selected_language_code)

def run_webcam_captioning(lang_code):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Webcam not found")
        return

    messagebox.showinfo("Instructions", "Press 'c' to capture, 'q' to quit")

    os.makedirs("images", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Image Captioning", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            save_path = "images/captured_frame.jpg"
            cv2.imwrite(save_path, frame)
            img = Image.open(save_path)
            generate_caption(img, lang_code)

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ======================================================================
# YOLO SIGN SCAN
# ======================================================================
class ObjectDetectionWithSound:
    def __init__(self, model_path="best.pt", detection_interval=5, conf_threshold=0.6):
        self.model = YOLO(model_path)
        self.detection_interval = detection_interval
        self.conf_threshold = conf_threshold
        self.last_detection_time = {}
        pygame.mixer.init()

    def play_sound_for_class(self, class_name):
        audio_file = f"{class_name}.mp3"
        if not os.path.exists(audio_file):
            tts = gTTS(text=f"Alert: {class_name} detected!", lang='en')
            tts.save(audio_file)
        pygame.mixer.music.load(audio_file)
        pygame.mixer.music.play()

    def detect_and_play_sound(self):
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            messagebox.showerror("Error", "Camera not found")
            return

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            results = self.model.predict(source=frame, conf=self.conf_threshold, verbose=False)
            annotated = results[0].plot()
            cv2.imshow("Sign Board Detection", annotated)

            detections = results[0].boxes
            current_time = time.time()

            for box in detections:
                class_index = int(box.cls[0])
                class_name = self.model.names[class_index]

                if class_name not in self.last_detection_time or \
                   (current_time - self.last_detection_time[class_name]) > self.detection_interval:
                    self.last_detection_time[class_name] = current_time
                    self.play_sound_for_class(class_name)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cam.release()
        cv2.destroyAllWindows()

# ======================================================================
# GUI WINDOWS
# ======================================================================

# ========================= Login Window ================================
def check_login():
    if username_entry.get() == "admin" and password_entry.get() == "admin123":
        login_window.destroy()
        open_main_menu()
    else:
        messagebox.showerror("Login Failed", "Wrong username or password")
# ========================= Modern Login Window ================================
login_window = tk.Tk()
login_window.title("Login")
login_window.geometry("520x620")
login_window.configure(bg="#dbe7f3")

# ---- Shadow FIRST (so it stays behind) ----
shadow = tk.Frame(login_window, bg="#a5b9cc")
shadow.place(relx=0.5, rely=0.5 + 0.01, anchor="center", width=430, height=550)

# ---- Main Card (on top) ----
card = tk.Frame(
    login_window,
    bg="#ffffff",
    bd=0
)
card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=540)

# Bring card above shadow
card.lift()

# ---- Cover Image ----
login_img = Image.open(COVER_IMAGE).resize((590, 140))
login_img_tk = ImageTk.PhotoImage(login_img)
tk.Label(card, image=login_img_tk, bg="#ffffff").pack(pady=15)

# ---- Title ----
tk.Label(
    card,
    text="Welcome Back",
    font=("Segoe UI", 22, "bold"),
    fg="#1c3c55",
    bg="#ffffff"
).pack(pady=5)

tk.Label(
    card,
    text="Login to continue",
    font=("Segoe UI", 12),
    fg="#4a6572",
    bg="#ffffff"
).pack(pady=(0,20))

# ---- Username Field ----
tk.Label(card, text="Username", font=("Segoe UI", 13), fg="#2f4f60", bg="#ffffff").pack(anchor="w", padx=40)
username_entry = tk.Entry(
    card, font=("Segoe UI", 13),
    bd=0, relief="flat",
    highlightthickness=1, highlightbackground="#94a9b7"
)
username_entry.pack(pady=8, padx=40, ipady=6, fill="x")

# ---- Password Field ----
tk.Label(card, text="Password", font=("Segoe UI", 13), fg="#2f4f60", bg="#ffffff").pack(anchor="w", padx=40)
password_entry = tk.Entry(
    card, show="*", font=("Segoe UI", 13),
    bd=0, relief="flat",
    highlightthickness=1, highlightbackground="#94a9b7"
)
password_entry.pack(pady=8, padx=40, ipady=6, fill="x")

# ---- Login Button (now visible) ----
login_btn = tk.Button(
    card,
    text="LOGIN",
    font=("Segoe UI", 14, "bold"),
    fg="white",
    bg="#3b7ddd",
    activebackground="#2e73d4",
    width=18,
    height=1,
    relief="flat",
    cursor="hand2",
    command=check_login
)
login_btn.pack(pady=35)



# ===================== Main Menu ======================================
def open_main_menu():
    menu = tk.Tk()
    menu.title("Vision–Language Application")
    menu.geometry("900x700")
    menu.configure(bg="#dbe7f3")

    img = Image.open(COVER_IMAGE).resize((900, 350))
    img_tk = ImageTk.PhotoImage(img)
    tk.Label(menu, image=img_tk).pack()
    menu.image = img_tk

    tk.Label(menu, text="Choose an Operation", font=("Arial", 22, "bold"),bg="#dbe7f3").pack(pady=20),

    tk.Button(menu, text="Image Captioning", font=("Arial", 16), width=30,bg="#dbe7f3",
              command=open_caption_screen).pack(pady=15)

    tk.Button(menu, text="Sign Board Detection", font=("Arial", 16), width=30,bg="#dbe7f3",
              command=lambda: ObjectDetectionWithSound().detect_and_play_sound()).pack(pady=15)

    menu.mainloop()

# ============= Caption Screen (Language Selection) =====================
def open_caption_screen():
    win = tk.Toplevel()
    win.title("Image Captioning")
    win.geometry("400x450")
    win.configure(bg="#dbe7f3")

    tk.Label(win, text="Select Language for Caption Speech", font=("Arial", 16),bg="#dbe7f3").pack(pady=20)

    lang_var = tk.IntVar()

    for key, (name, _) in language_map.items():
        tk.Radiobutton(win, text=name, value=key, variable=lang_var, font=("Arial", 12),bg="#dbe7f3").pack(anchor="w")

    def start_caption():
        choice = lang_var.get()
        if choice not in language_map:
            messagebox.showerror("Error", "Select a language")
            return
        _, lang_code = language_map[choice]
        run_webcam_captioning(lang_code)

    tk.Button(win, text="Start Captioning", font=("Arial", 16),bg="#dbe7f3", command=start_caption).pack(pady=25)

# ======================================================================
login_window.mainloop()
