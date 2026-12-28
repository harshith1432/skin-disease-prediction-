# 🩺 DermaCare AI: Advanced Skin Disease Analysis

[![CI](https://github.com/harshith1432/skin-disease-prediction-/actions/workflows/ci.yml/badge.svg)](https://github.com/harshith1432/skin-disease-prediction-/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.12-blue.svg)

DermaCare AI is a professional healthcare application designed to provide preliminary skin disease identification using deep learning and clinical insights powered by LLMs. It features a modern glassmorphism dashboard, persistent history tracking with PostgreSQL, and a unique visual reference system for pattern matching.

---

## ✨ Key Features

- 🔬 **AI-Powered Diagnostics**: Uses a refined MobileNetV2 architecture to identify 20+ skin conditions with high precision.
- 📂 **Persistent Clinical History**: Full integration with PostgreSQL to track patient scans, predictions, and clinical notes over time.
- 🖼️ **Visual Reference System**: Automatically retrieves and displays the most similar clinical case from the training dataset for visual verification.
- 🤖 **AI Assistant (Llama-3)**: Provides contextual clinical insights and potential remedies based on the identified condition.
- 💻 **Premium Dashboard**: A responsive, medical-themed UI built with glassmorphism principles and real-time analysis animations.
- 🔒 **Secure Authentication**: Multi-user support with session-based security and encrypted password storage.

---

## 🛠️ Technology Stack

- **Backend**: Python (Flask)
- **Deep Learning**: TensorFlow / Keras (MobileNetV2)
- **Database**: PostgreSQL (Neon.tech)
- **LLM Integration**: Hugging Face API (Meta-Llama-3-8B-Instruct)
- **Frontend**: Vanilla CSS (Glassmorphism), JavaScript (ES6+), HTML5
- **Vector Search**: NumPy-based Cosine Similarity for visual pattern matching

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- PostgreSQL Database (e.g., [Neon.tech](https://neon.tech))
- Hugging Face API Key (for clinical insights)

### 2. Installation
```powershell
# Clone the repository
git clone https://github.com/harshith1432/skin-disease-prediction-.git
cd skin-disease-prediction-

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root directory and add the following:
```env
FLASK_SECRET=your_secret_key_here
HF_API_KEY=your_hugging_face_token
DATABASE_URL=postgresql://user:password@host:port/dbname
PORT=5000
FLASK_DEBUG=False
```

### 4. Database Setup
The application automatically handles table creation on the first run using `db.py`.

### 5. Running the Application
```powershell
python app.py
```
Access the dashboard at `http://localhost:5000`.

---

## 📁 Repository Structure

- `app.py`: Main application entry point and API routes.
- `db.py`: Database schema management and persistence layer.
- `model/`: Contains `skin_disease_model.h5` and `embeddings.npy` (weights & vector search indices).
- `static/`: Frontend assets (styles, interactive JS, images).
- `templates/`: Jinja2 templates for the dashboard UI.

---

## ⚠️ Disclaimer
This application is a **prototype for educational purposes** and is not intended to replace professional medical diagnosis. Always consult a certified dermatologist for skin health concerns.

---

## 🤝 Contributing
Contributions are welcome! If you find a bug or want to suggest an improvement, please open an issue or submit a pull request.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.