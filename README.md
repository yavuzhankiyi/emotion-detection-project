# Emotion Detection Project

A computer vision application that detects faces and predicts facial emotions using a **Convolutional Neural Network (CNN)**. The project supports image-based prediction, real-time camera inference, a Streamlit interface, and model performance visualization.

## Overview

The application detects a face in an input image, preprocesses the detected region, and classifies the facial expression into one of seven emotion categories.

Supported emotions:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## Features

- Facial emotion prediction from uploaded images
- Real-time emotion detection using a webcam
- Streamlit-based interactive interface
- OpenCV face detection
- CNN-based emotion classification
- Training accuracy and loss visualization
- Confusion matrix generation
- Classification report generation
- Modular training and prediction scripts

## Technologies

| Area | Technology |
|---|---|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV |
| Interface | Streamlit, Streamlit WebRTC |
| Data Processing | NumPy, Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |

## How It Works

```text
1. An image or camera frame is received.
2. OpenCV detects the face.
3. The face region is cropped.
4. The image is resized to 48×48 pixels.
5. Pixel values are normalized.
6. The processed image is passed to the CNN model.
7. The model predicts an emotion class.
8. The prediction is displayed to the user.
```

## Project Structure

```text
EmotionDetectionProject/
├── dataset/
│   └── fer2013.csv
├── model/
│   └── emotion_model.h5
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── src/
│   ├── app.py
│   ├── train_model.py
│   ├── predict_utils.py
│   ├── predict_image.py
│   └── camera_test.py
├── requirements.txt
└── README.md
```

> The dataset and trained model are not included in the repository because of file-size limitations.

## Dataset

The project is designed to use the **FER2013** facial expression dataset.

Place the dataset file at:

```text
dataset/fer2013.csv
```

The CSV file must contain the following columns:

```text
emotion,pixels,Usage
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- A webcam for real-time prediction
- FER2013 dataset
- A modern web browser with camera permissions

### 1. Clone the Repository

```bash
git clone https://github.com/yavuzhankiyi/emotion-detection-project.git
cd emotion-detection-project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Training the Model

Make sure `dataset/fer2013.csv` exists, then run:

```bash
python src/train_model.py
```

After training, the model is saved to:

```text
model/emotion_model.h5
```

Training outputs are stored in the `results/` directory.

## Running the Application

### Streamlit Interface

```bash
streamlit run src/app.py
```

The interface includes:

- Image prediction
- Live camera prediction
- Model performance results
- Project information

### Single Image Prediction

```bash
python src/predict_image.py --image test.jpg
```

### Webcam Prediction

```bash
python src/camera_test.py
```

Press `q` to close the OpenCV camera window.

## Model Evaluation

The training process generates:

- Accuracy graph
- Loss graph
- Confusion matrix
- Classification report

These files are available in the `results/` directory.

## Notes

- Train the model before running prediction features.
- The Streamlit application requires `model/emotion_model.h5`.
- Camera access must be allowed in the browser.
- Clear, front-facing, well-lit facial images generally produce better results.
- Prediction quality depends on dataset balance, image quality, and model performance.

## Future Improvements

- Improve model accuracy with transfer learning
- Add face tracking for video streams
- Support multiple faces in one frame
- Add Docker support
- Add automated tests
- Deploy the Streamlit application
- Add model versioning and experiment tracking

## Author

**Yavuzhan Kıyı**

- GitHub: [@yavuzhankiyi](https://github.com/yavuzhankiyi)
- LinkedIn: [Yavuzhan Kıyı](https://www.linkedin.com/in/yavuzhan-kiyi-a35a34274)
