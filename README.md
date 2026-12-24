# 🧾 Multi-Product Classifier - Multi-Domain Image Classification API

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-teal.svg)](https://fastapi.tiangolo.com/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E.svg)](https://huggingface.co/)
[![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI%20Server-499848.svg)](https://www.uvicorn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Multi-Product Classifier** is a FastAPI-based image classification API that categorizes product images across three distinct domains: **cars**, **fashion**, and **food**. Each domain is served by a fine-tuned Hugging Face ViT checkpoint that is dynamically loaded and patched into a single unified API interface.

---

## ✨ Key Features

### 🎯 1. Multi-Domain Image Classification
- Separate inference modules for **car**, **fashion**, and **food** classification.
- Each module uses its own fine-tuned Hugging Face image-classification pipeline.

### ⚡ 2. Dynamic Module Loading
- Inference scripts are imported at runtime using `importlib` and patched with the correct model paths.
- Model paths are resolved and normalized to POSIX format for Hugging Face compatibility.

### 🔍 3. Fine-Tuned Vision Transformer Checkpoints
- Car, fashion, and food models are fine-tuned from `google/vit-base-patch16-224-in21k`.
- Checkpoints are loaded via the `pipeline("image-classification", ...)` API.

### 📊 4. FastAPI Endpoints
- `POST /predict_car/`, `POST /predict_fashion/`, and `POST /predict_food/` accept base64-encoded images.
- Returns the most confident label and score for each image with proper error handling.

### 🧪 5. Base64 Image Input
- Supports `.jpg`, `.jpeg`, and `.png` images encoded as base64 strings.
- Images are decoded and loaded with Pillow before inference.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Client] --> B[Base64-Encoded Image]
    B --> C[FastAPI Endpoint]
    C --> D[Decode & Load Image with Pillow]
    D --> E[Dynamic Inference Module]
    E --> F[Hugging Face Pipeline - ViT Checkpoint]
    F --> G[Top Label & Score]
    G --> H[JSON Response]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **API Framework**: FastAPI with Uvicorn
- **Data Validation**: Pydantic

### Model Serving & Inference
- **Transformers**: Hugging Face Transformers (ViT image classification)
- **Checkpoints**: `google/vit-base-patch16-224-in21k` fine-tuned per domain

### Data & Processing
- **Image Processing**: Pillow, numpy
- **Encoding**: base64, python-dotenv

---

## 🚀 Getting Started

### Prerequisites
- **Python**: 3.x
- **Model Checkpoints**: Fine-tuned `final_model` folders for each domain

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Multi-Product_classifier.git
cd Multi-Product_classifier
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
```

- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the App
```bash
uvicorn main:app --reload
```

Then visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive Swagger UI.

---

## 📏 Results

| Model | Accuracy | Macro F1 | Test images | What it covers |
|---|---|---|---|---|
| Fashion | 0.92 | 0.92 | 2,000 | All 10 Fashion-MNIST classes, trained on 8,000 images |
| Food | 0.92 | 0.92 | 2,000 | **Only 14 of the 101 Food-101 dishes** |
| Cars | not reliable yet | not reliable yet | | See below |

- **Food:** the training sample was the first 10,000 rows of a dataset sorted by dish, so the model never saw the other 87 dishes.
- **Cars:** the notebook shows 0.81 accuracy, but pictures were copied before the split, so the same photo can be in both training and test. The real score is probably lower.

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the API:

- Send a `POST /predict_car/` request with a base64-encoded image to receive the top predicted label and score.
- Example request body:

```json
{
  "image": "base64_encoded_image_string"
}
```

- Example response:

```json
{
  "model": "car",
  "prediction": {
    "label": "Sedan",
    "score": 0.9876
  }
}
```

---

## 📁 Project Structure

```text
Multi-Product_classifier/
├── main.py                            # FastAPI app with /predict_* endpoints
├── requirements.txt                   # Python dependencies
├── Notebooks/
│   ├── car_classifier/
│   │   ├── car_classifier.ipynb       # ViT fine-tuning for car classification
│   │   └── infer_car.py               # Car inference logic
│   ├── fashion_classifier/
│   │   ├── main.ipynb                 # ViT fine-tuning for fashion classification
│   │   └── infer_fashion.py           # Fashion inference logic
│   └── Food_classifier/
│       ├── main.ipynb                 # ViT fine-tuning for food classification
│       └── infer_food.py              # Food inference logic
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
