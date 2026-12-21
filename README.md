# Currency Note Recognition

Classifies a banknote photo as Afghan afghani or Pakistani rupee. The app reports class probabilities; it does not identify denominations or authenticate cash.

## Live Demo

[Open the demo listed on the portfolio](https://currencynoterecongnizer.streamlit.app/).

## Tech Stack

Python, Streamlit, TensorFlow/Keras with ResNet50, NumPy, Pillow, and Matplotlib.

## Getting Started

```bash
git clone https://github.com/nomankhan0347893-web/Currency-Note-Recognizer.git
cd Currency-Note-Recognizer
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Environment Variables

No project-specific environment variables are required for the documented local workflow.

## Model and Training

Inference uses the bundled `models/model.keras` and class names in [models/class_names.json](models/class_names.json). No training is required to start the app. If validation history is available, the interface shows results recorded during training; that is not an independent test.

To retrain, provide your own labeled image folders, set `dataset_path` in [train_model.py](train_model.py) to that directory, and check the training pipeline before running it. No training dataset is included in the repository. The committed preprocessing code appears to misspell a training option, so retraining is not described as a verified workflow.

## License

[Apache License 2.0](LICENSE).
