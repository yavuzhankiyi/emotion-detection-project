"""
Görüntülerden Duygu Tahmini Projesi
Ortak yardımcı fonksiyonlar.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras.models import load_model


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "emotion_model.h5")

# FER2013 veri setinin standart sınıf sırası
EMOTION_LABELS_EN: List[str] = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

EMOTION_LABELS_TR: List[str] = [
    "Sinirli",
    "İğrenmiş",
    "Korkmuş",
    "Mutlu",
    "Üzgün",
    "Şaşkın",
    "Nötr",
]

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)


def load_emotion_model(model_path: str = MODEL_PATH):
    """Eğitilmiş Keras modelini yükler."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model bulunamadı: {model_path}. Önce src/train_model.py dosyasını çalıştırın."
        )

    return load_model(model_path)


def preprocess_face(gray_face: np.ndarray) -> np.ndarray:
    """Yüz bölgesini modelin beklediği 48x48x1 formata dönüştürür."""
    face = cv2.resize(gray_face, (48, 48))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)  # 48x48x1
    face = np.expand_dims(face, axis=0)   # 1x48x48x1

    return face


def detect_faces(image_bgr: np.ndarray):
    """BGR görüntüde yüzleri algılar ve gri görüntüyle birlikte döndürür."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40),
    )

    return gray, faces


def get_turkish_font(font_size: int = 24):
    """
    Türkçe karakter destekleyen font döndürür.
    Windows için Arial fontu kullanılır.
    Arial bulunamazsa varsayılan PIL fontuna düşer.
    """
    possible_fonts = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]

    for font_path in possible_fonts:
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, font_size)

    return ImageFont.load_default()


def draw_turkish_text(
    image_bgr: np.ndarray,
    text: str,
    position: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    font_size: int = 24,
) -> np.ndarray:
    """
    OpenCV görüntüsü üzerine Türkçe karakter destekli yazı yazar.

    OpenCV'nin cv2.putText fonksiyonu Türkçe karakterleri düzgün yazamadığı için
    PIL ImageDraw kullanılır.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)

    font = get_turkish_font(font_size)

    # OpenCV BGR, PIL RGB kullandığı için renk sırası çevrilir.
    rgb_color = (color[2], color[1], color[0])

    draw.text(position, text, font=font, fill=rgb_color)

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def predict_emotions_on_image(
    image_bgr: np.ndarray,
    model,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """
    Görüntüdeki yüzleri bulur, her yüz için duygu tahmini yapar.

    Dönen değer:
    - Üzerine kutu ve Türkçe karakter destekli metin çizilmiş görüntü
    - Tahmin sonuçları listesi
    """
    output = image_bgr.copy()
    gray, faces = detect_faces(image_bgr)
    results: List[Dict[str, object]] = []

    for (x, y, w, h) in faces:
        face_roi = gray[y:y + h, x:x + w]
        prepared_face = preprocess_face(face_roi)

        predictions = model.predict(prepared_face, verbose=0)[0]
        class_index = int(np.argmax(predictions))
        confidence = float(predictions[class_index])

        label_tr = EMOTION_LABELS_TR[class_index]
        label_en = EMOTION_LABELS_EN[class_index]

        label_text = f"{label_tr} (%{confidence * 100:.1f})"

        # Yüz bölgesinin etrafına kutu çizilir.
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        # Türkçe karakter destekli yazı çizilir.
        text_x = int(x)
        text_y = int(max(y - 32, 5))

        output = draw_turkish_text(
            output,
            label_text,
            (text_x, text_y),
            color=(0, 255, 0),
            font_size=24,
        )

        results.append(
            {
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "emotion_tr": label_tr,
                "emotion_en": label_en,
                "confidence": confidence,
                "probabilities": {
                    EMOTION_LABELS_TR[i]: float(predictions[i])
                    for i in range(len(EMOTION_LABELS_TR))
                },
            }
        )

    return output, results