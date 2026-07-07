# Görüntülerden Duygu Tahmini

Bu projede, insan yüz görüntülerinden duygu tahmini yapan bir bilgisayar görmesi uygulaması geliştirilmiştir. Sistem, görüntü üzerinde yüz algılama işlemi yapar ve algılanan yüzü CNN tabanlı derin öğrenme modeli ile sınıflandırarak kişinin duygu durumunu tahmin eder.


## Proje Seviyesi

Bu proje 3. seviye olarak hazırlanmıştır:

- Fotoğraf yükleyerek duygu tahmini
- Kamera ile canlı duygu tahmini
- Streamlit arayüzü
- Eğitim doğruluk grafiği
- Eğitim kayıp grafiği
- Confusion matrix
- Classification report

## Tahmin Edilen Duygular

Model 7 farklı duygu sınıfını tahmin eder:

1. Sinirli
2. İğrenmiş
3. Korkmuş
4. Mutlu
5. Üzgün
6. Şaşkın
7. Nötr

## Kullanılan Teknolojiler

- Python
- OpenCV
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Streamlit WebRTC

## Proje Klasör Yapısı

EmotionDetectionProject/
│
├── dataset/
│   └── fer2013.csv
│
├── model/
│   └── emotion_model.h5
│
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── src/
│   ├── app.py
│   ├── train_model.py
│   ├── predict_utils.py
│   ├── predict_image.py
│   └── camera_test.py
│
├── requirements.txt
└── README.md

## Kurulum

Önce proje klasörüne girin:

```bash
cd C:\EmotionDetectionProject
```

Sanal ortam oluşturun:

```bash
py -m venv .venv
```

Windows için sanal ortamı aktif edin:

```bash
.venv\Scripts\activate
```

Gerekli kütüphaneleri yükleyin:

```bash
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

## Veri Seti

Bu proje FER2013 veri seti ile çalışacak şekilde hazırlanmıştır.

İndirilen veri setindeki `fer2013.csv` dosyası şu klasöre konulmalıdır:

```text
dataset/fer2013.csv
```

CSV dosyasının şu kolonları içermesi beklenir:

```text
emotion,pixels,Usage
```

## Model Eğitimi

Modeli eğitmek için:

```bash
python src/train_model.py
```

Eğitim sonunda model şu konuma kaydedilir:

```text
model/emotion_model.h5
```

Ayrıca performans çıktıları `results/` klasörüne kaydedilir.

## Fotoğraf Üzerinden Test

Tek bir fotoğraf üzerinde tahmin yapmak için:

```bash
python src/predict_image.py --image test.jpg
```

## Kamera Üzerinden Test

OpenCV ile kamera testi için:

```bash
python src/camera_test.py
```

Çıkmak için `q` tuşuna basılır.

## Streamlit Arayüzünü Çalıştırma

Ana uygulamayı açmak için:

```bash
streamlit run src/app.py
```

Açılan arayüzde şu bölümler bulunur:

- Fotoğraf ile Tahmin
- Kamera ile Canlı Tahmin
- Model Performansı
- Proje Bilgisi

## Projenin Çalışma Mantığı

```text
1. Görüntü alınır.
2. OpenCV ile yüz algılama yapılır.
3. Yüz bölgesi kırpılır.
4. Yüz görüntüsü 48x48 boyutuna getirilir.
5. Görüntü normalize edilir.
6. CNN modeline verilir.
7. Duygu sınıfı tahmin edilir.
8. Sonuç kullanıcıya gösterilir.
```

## Notlar

- Model dosyası oluşmadan Streamlit uygulaması çalışmaz.
- Kamera özelliği için tarayıcıdan kamera izni verilmelidir.
- Daha iyi sonuç için yüzün net, aydınlık ve önden göründüğü fotoğraflar kullanılmalıdır.
-Model dosyası bulunmuyorsa önce train_model.py çalıştırılmalıdır.
-Kamera özelliği için tarayıcıdan kamera izni verilmelidir.
-Daha doğru tahmin için yüzün net, önden çekilmiş ve iyi aydınlatılmış olması önerilir.
-dataset/fer2013.csv dosyası bulunmadan model eğitimi yapılamaz.
-results klasöründeki grafikler ve raporlar model eğitimi tamamlandıktan sonra oluşur.

Proje Özeti

Bu proje, görüntülerden duygu tahmini yapabilen uçtan uca bir bilgisayar görmesi uygulamasıdır. Sistem, yüz algılama, görüntü ön işleme, CNN tabanlı sınıflandırma, fotoğraf ile tahmin, kamera ile canlı tahmin ve model performans görselleştirme adımlarını içermektedir.