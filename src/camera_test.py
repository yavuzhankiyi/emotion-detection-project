"""
Bilgisayar kamerası ile canlı duygu tahmini.

Kullanım:
    python src/camera_test.py

Çıkmak için q tuşuna basın.
"""

from __future__ import annotations

import cv2

from predict_utils import load_emotion_model, predict_emotions_on_image


def main():
    model = load_emotion_model()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı. Kamera iznini ve cihaz bağlantısını kontrol edin.")

    print("Kamera açıldı. Çıkmak için q tuşuna basın.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kameradan görüntü alınamadı.")
            break

        output, _ = predict_emotions_on_image(frame, model)
        cv2.imshow("Canlı Duygu Tahmini", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
