"""
FER2013 veri seti ile CNN tabanlı duygu tahmini modeli eğitimi.

Çalıştırma:
    python src/train_model.py

Beklenen veri seti:
    dataset/fer2013.csv

CSV formatı genellikle şu kolonlara sahiptir:
    emotion,pixels,Usage
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

from predict_utils import EMOTION_LABELS_TR

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "fer2013.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model.h5")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_fer2013_dataset():
    """FER2013 CSV dosyasını okuyup görüntü ve etiket dizilerine dönüştürür."""
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "dataset/fer2013.csv bulunamadı. FER2013 veri setini indirip bu klasöre koymalısınız."
        )

    df = pd.read_csv(DATASET_PATH)

    if "emotion" not in df.columns or "pixels" not in df.columns:
        raise ValueError("CSV dosyasında 'emotion' ve 'pixels' kolonları bulunmalıdır.")

    images = []
    labels = []

    for _, row in df.iterrows():
        pixels = np.array(row["pixels"].split(), dtype="float32")
        image = pixels.reshape(48, 48, 1) / 255.0
        images.append(image)
        labels.append(int(row["emotion"]))

    X = np.array(images, dtype="float32")
    y = np.array(labels, dtype="int32")

    if "Usage" in df.columns:
        train_mask = df["Usage"] == "Training"
        test_mask = df["Usage"].isin(["PublicTest", "PrivateTest"])

        X_train = X[train_mask.values]
        y_train = y[train_mask.values]
        X_test = X[test_mask.values]
        y_test = y[test_mask.values]

        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.15,
            random_state=42,
            stratify=y_train,
        )
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=42,
            stratify=y,
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=42,
            stratify=y_temp,
        )

    y_train_cat = to_categorical(y_train, num_classes=7)
    y_val_cat = to_categorical(y_val, num_classes=7)
    y_test_cat = to_categorical(y_test, num_classes=7)

    return X_train, X_val, X_test, y_train, y_val, y_test, y_train_cat, y_val_cat, y_test_cat


def build_cnn_model():
    """CNN model mimarisini oluşturur."""
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(48, 48, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.30),

        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.35),

        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.50),
        Dense(7, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_graphs(history):
    """Accuracy ve loss grafiklerini results klasörüne kaydeder."""
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Eğitim Accuracy")
    plt.plot(history.history["val_accuracy"], label="Doğrulama Accuracy")
    plt.title("Model Accuracy Grafiği")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_graph.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Eğitim Loss")
    plt.plot(history.history["val_loss"], label="Doğrulama Loss")
    plt.title("Model Loss Grafiği")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "loss_graph.png"), dpi=300)
    plt.close()


def save_evaluation_outputs(model, X_test, y_test, y_test_cat):
    """Test sonuçlarını ve confusion matrix çıktısını kaydeder."""
    test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    report = classification_report(
        y_test,
        y_pred,
        target_names=EMOTION_LABELS_TR,
        zero_division=0,
    )

    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w", encoding="utf-8") as file:
        file.write(f"Test Loss: {test_loss:.4f}\n")
        file.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        file.write(report)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=EMOTION_LABELS_TR)
    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()


def main():
    print("Veri seti okunuyor...")
    X_train, X_val, X_test, y_train, y_val, y_test, y_train_cat, y_val_cat, y_test_cat = load_fer2013_dataset()

    print("Model oluşturuluyor...")
    model = build_cnn_model()
    model.summary()

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}

    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, verbose=1),
    ]

    print("Model eğitiliyor...")
    history = model.fit(
        X_train,
        y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=35,
        batch_size=64,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    print("Grafikler kaydediliyor...")
    save_training_graphs(history)

    print("Model değerlendiriliyor...")
    save_evaluation_outputs(model, X_test, y_test, y_test_cat)

    model.save(MODEL_PATH)
    print(f"Model kaydedildi: {MODEL_PATH}")
    print("İşlem tamamlandı.")


if __name__ == "__main__":
    main()
