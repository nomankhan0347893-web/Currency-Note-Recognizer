# 💰 Currency Note Recognition System

An AI-powered **deep learning web application** that classifies currency notes using **ResNet50 Transfer Learning**.  
Built with **Streamlit + TensorFlow**, this system recognizes **Pakistani 🇵🇰 and Afghani 🇦🇫 currency notes** with confidence scoring.

---

## 🌐 Live Demo

👉 Try the app here:  
https://currencynoterecongnizer.streamlit.app

---

## 📌 Project Overview

This project uses a **deep learning image classification model (ResNet50)** to identify currency notes from uploaded images.

It provides:
- Real-time prediction
- Confidence score
- Class probability distribution
- Clean interactive UI using Streamlit

---

## 🚀 Features

✔ Upload currency note images (JPG, JPEG, PNG)  
✔ AI-based classification using ResNet50  
✔ Supports 🇵🇰 Pakistani & 🇦🇫 Afghani currency notes  
✔ Confidence score display  
✔ Probability distribution visualization  
✔ Modern Streamlit UI with custom styling  
✔ Model performance tracking  

---

## 🧠 Tech Stack

- Python 🐍  
- TensorFlow / Keras 🤖  
- ResNet50 (Transfer Learning)  
- Streamlit 🎈  
- Pillow 🖼️  
- JSON (for training history)

---

## 📂 Project Structure
Currency-Note-Recognizer/
│
├── app.py # Streamlit main app
├── utils/
│ └── predict.py # Model loading & prediction logic
│
├── models/
│ ├── model.keras # Trained ResNet50 model
│ └── history.json # Training accuracy history
│
├── requirements.txt # Dependencies
└── README.md # Documentation


---

## ⚙️ How It Works

1. User uploads a currency note image  
2. Image is preprocessed using Pillow  
3. ResNet50 model analyzes features  
4. Model predicts currency class  
5. Confidence score is calculated  
6. Probabilities for all classes are displayed  

---

## 📊 Model Details

- Architecture: **ResNet50 (Transfer Learning)**
- Framework: **TensorFlow / Keras**
- Output: Multi-class classification
- Evaluation: Accuracy + Validation Accuracy tracking

---

## 📈 Output Example

- Prediction: 🇵🇰 Pakistani Rupee  
- Confidence: 92.45%  
- Class Probabilities:
  - Pakistani: 92.45%
  - Afghani: 7.55%

---

## ⚠️ Limitations

- Works best with clear, front-facing currency images  
- Low lighting may reduce accuracy  
- Only supports trained classes (Pakistani & Afghani notes)  
- Not suitable for damaged or folded notes  

---

## 🔮 Future Improvements

- 🌍 Add more currencies (USD, EUR, INR, etc.)  
- 📱 Mobile camera real-time scanning  
- 🧾 Improve dataset size for higher accuracy  
- ⚡ Optimize model for faster inference  
- 🔍 Add counterfeit detection system  

---

## 👨‍💻 Developer

**Noman Khan**  
AI & Computer Vision Enthusiast  

- 🔗 LinkedIn: https://www.linkedin.com/in/noman-khan-95787139b  
- 💻 GitHub: https://github.com/nomankhan0347893-web/Currency-Note-Recognizer  

---

## 🌐 Deployment

Deployed using **Streamlit Cloud**

👉 https://currencynoterecongnizer.streamlit.app

---

## 📜 License

This project is open-source and available for educational purposes.
