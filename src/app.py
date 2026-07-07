"""
Streamlit arayüzü: Görüntülerden Duygu Tahmini

Çalıştırma:
    streamlit run src/app.py
"""

from __future__ import annotations

import os

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from predict_utils import MODEL_PATH, load_emotion_model, predict_emotions_on_image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


st.set_page_config(
    page_title="Görüntülerden Duygu Tahmini",
    page_icon="😊",
    layout="wide",
)


@st.cache_resource
def get_model():
    """Modeli yalnızca bir kez yükler."""
    return load_emotion_model(MODEL_PATH)


class EmotionVideoProcessor(VideoProcessorBase):
    """Streamlit webcam akışında her kareye duygu tahmini uygular."""

    def __init__(self):
        self.model = get_model()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        output, _ = predict_emotions_on_image(image, self.model)
        return av.VideoFrame.from_ndarray(output, format="bgr24")


def show_project_header():
    st.title("Görüntülerden Duygu Tahmini")
    st.write(
        "Bu uygulama, yüz görüntülerinden duygu tahmini yapmak için "
        "OpenCV ve CNN tabanlı derin öğrenme modelini kullanır."
    )


def show_model_warning() -> bool:
    """Model dosyası yoksa kullanıcıyı uyarır."""
    if not os.path.exists(MODEL_PATH):
        st.error("Model dosyası bulunamadı: model/emotion_model.h5")
        st.info("Önce terminalden şu komutu çalıştırın: python src/train_model.py")
        return False

    return True


def show_prediction_table(results):
    """Tahmin sonuçlarını tablo ve grafik olarak gösterir."""
    if not results:
        st.warning(
            "Görselde yüz algılanamadı. Daha net ve önden çekilmiş bir yüz fotoğrafı deneyin."
        )
        return

    rows = []
    for i, result in enumerate(results, start=1):
        rows.append(
            {
                "Yüz": i,
                "Tahmin Edilen Duygu": result["emotion_tr"],
                "Güven Oranı": f"%{result['confidence'] * 100:.2f}",
            }
        )

    st.subheader("Tahmin Sonuçları")
    st.dataframe(pd.DataFrame(rows), width="stretch")

    for i, result in enumerate(results, start=1):
        st.write(f"**Yüz {i} için olasılık dağılımı:**")

        probability_df = pd.DataFrame(
            {
                "Duygu": list(result["probabilities"].keys()),
                "Olasılık": [
                    round(value * 100, 2)
                    for value in result["probabilities"].values()
                ],
            }
        )

        st.bar_chart(probability_df, x="Duygu", y="Olasılık")


def image_upload_page(model):
    """Fotoğraf yükleme ile duygu tahmini sayfası."""
    st.header("Fotoğraf Yükleyerek Duygu Tahmini")

    uploaded_file = st.file_uploader(
        "Bir yüz fotoğrafı yükleyin",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.info("Tahmin yapmak için bir görsel yükleyin.")
        return

    image_pil = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image_pil)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    output_bgr, results = predict_emotions_on_image(image_bgr, model)
    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Yüklenen Görsel")
        st.image(image_rgb, width="stretch")

    with col2:
        st.subheader("Tahmin Sonucu")
        st.image(output_rgb, width="stretch")

    show_prediction_table(results)


def camera_page():
    """Kamera ile canlı duygu tahmini sayfası."""
    st.header("Kamera ile Canlı Duygu Tahmini")
    st.write(
        "Kamerayı başlattığınızda sistem yüzünüzü algılar ve duygu tahminini "
        "görüntü üzerine yazar."
    )

    st.info(
        "Kamera açılmazsa tarayıcıdan kamera izni verildiğinden emin olun. "
        "START butonuna bastıktan sonra gerekirse SELECT DEVICE ile kameranızı seçin."
    )

    webrtc_streamer(
        key="emotion-detection-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=EmotionVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )


def results_page():
    """Model performans sonuçları sayfası."""
    st.header("Model Performans Sonuçları")
    st.write(
        "Bu bölümde eğitilen CNN modeline ait doğruluk, kayıp, karışıklık matrisi "
        "ve sınıflandırma raporu gösterilmektedir."
    )

    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    accuracy_path = os.path.join(RESULTS_DIR, "accuracy_graph.png")
    loss_path = os.path.join(RESULTS_DIR, "loss_graph.png")
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")

    if not os.path.exists(report_path):
        st.warning("Henüz performans sonuçları oluşturulmamış. Önce modeli eğitin.")
        return

    st.subheader("Sınıflandırma Raporu")

    with open(report_path, "r", encoding="utf-8") as file:
        st.text(file.read())

    col1, col2 = st.columns(2)

    with col1:
        if os.path.exists(accuracy_path):
            st.image(
                accuracy_path,
                caption="Doğruluk Grafiği",
                width="stretch",
            )

        if os.path.exists(loss_path):
            st.image(
                loss_path,
                caption="Kayıp Grafiği",
                width="stretch",
            )

    with col2:
        if os.path.exists(cm_path):
            st.image(
                cm_path,
                caption="Karışıklık Matrisi",
                width="stretch",
            )


def info_page():
    """Proje bilgi sayfası."""
    st.header("Proje Bilgisi")

    st.markdown(
        """
        ### Kullanılan Yöntem

        Bu projede görüntü üzerindeki yüz bölgesi OpenCV ile algılanır.
        Algılanan yüz bölgesi 48x48 boyutuna getirilir ve CNN tabanlı
        derin öğrenme modeline verilir.

        ### Duygu Sınıfları

        - Sinirli
        - İğrenmiş
        - Korkmuş
        - Mutlu
        - Üzgün
        - Şaşkın
        - Nötr

        ### Proje Özellikleri

        - Fotoğraf yükleyerek duygu tahmini
        - Kamera ile canlı duygu tahmini
        - Tahmin güven oranı gösterimi
        - Sınıf olasılık grafikleri
        - Accuracy, loss ve confusion matrix çıktıları
        - Streamlit tabanlı kullanıcı arayüzü
        """
    )


def main():
    show_project_header()

    if not show_model_warning():
        st.stop()

    model = get_model()

    page = st.sidebar.radio(
        "Menü",
        [
            "Fotoğraf ile Tahmin",
            "Kamera ile Canlı Tahmin",
            "Model Performansı",
            "Proje Bilgisi",
        ],
    )

    if page == "Fotoğraf ile Tahmin":
        image_upload_page(model)
    elif page == "Kamera ile Canlı Tahmin":
        camera_page()
    elif page == "Model Performansı":
        results_page()
    else:
        info_page()


if __name__ == "__main__":
    main()