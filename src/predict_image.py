"""
Tek bir görsel üzerinden duygu tahmini yapar.

Kullanım:
    python src/predict_image.py --image test.jpg
"""

from __future__ import annotations

import argparse
import os

import cv2

from predict_utils import load_emotion_model, predict_emotions_on_image


def main():
    parser = argparse.ArgumentParser(description="Görüntüden duygu tahmini")
    parser.add_argument("--image", required=True, help="Tahmin yapılacak görselin dosya yolu")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Görsel bulunamadı: {args.image}")

    model = load_emotion_model()
    image = cv2.imread(args.image)

    if image is None:
        raise ValueError("Görsel okunamadı. Dosya yolunu ve formatı kontrol edin.")

    output, results = predict_emotions_on_image(image, model)

    if not results:
        print("Görselde yüz algılanamadı.")
    else:
        for index, result in enumerate(results, start=1):
            print(f"Yüz {index}: {result['emotion_tr']} - Güven: %{result['confidence'] * 100:.2f}")

    cv2.imshow("Duygu Tahmini", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
