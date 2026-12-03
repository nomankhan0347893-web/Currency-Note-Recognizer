# Currency Note Recognition

A deep learning classifier that identifies Pakistani and Afghan currency notes from a photograph, built with ResNet50 transfer learning and deployed as a Streamlit web application.

Live demo: https://currencynoterecongnizer.streamlit.app

## Description

This project answers a narrow question: given an image of a banknote, is it Pakistani or Afghan? The dataset covers both currencies, photographed front and back under varying light.

The model is a ResNet50 convolutional network pre-trained on ImageNet, with the convolutional base frozen and a small classification head trained on top. That is the right approach at this dataset size; training a full network from scratch would overfit long before it learned anything useful.

The application returns the predicted currency, a confidence score, and the probability assigned to each class.

## How It Works

Data loading uses `tf.keras.utils.image_dataset_from_directory` with an 80/20 split. Folder names become labels, so `dataset/PKR` and `dataset/Afghani` are the two classes.

Training images are augmented before the network sees them: random horizontal flips, a small rotation and a small zoom. Augmentation runs on the training split only. Both splits then pass through ResNet50's `preprocess_input`, which scales pixels to the range the ImageNet weights expect.

The model is a frozen ResNet50 base, global average pooling, a 256-unit dense layer with ReLU, dropout at 0.5, and a two-unit softmax. Freezing the base preserves the ImageNet features while the head learns the currency boundary.

Training uses Adam at 0.001 with categorical cross-entropy, a ModelCheckpoint that saves the best validation weights, and early stopping with patience 5.

Inference resizes to 224 by 224, applies the same preprocessing, and reads the softmax output. Class names are stored in `models/class_names.json` beside the model so the mapping cannot drift.

## Results

The model is a two-class classifier, so chance performance is fifty percent. The app reports the best validation accuracy from `models/history.json` when that file is present, which is the honest figure to quote rather than an estimate.

Separating two currencies is an easier problem than separating denominations within one. The dataset hierarchy already organises notes by denomination, so extending to denomination classification is possible later, but the current model collapses that hierarchy into a single binary decision.

## Tech Stack

- TensorFlow and Keras for the model
- ResNet50 pre-trained weights from ImageNet
- Streamlit for the interface
- Pillow for image loading
- NumPy for array handling
- Matplotlib for the standalone evaluation script

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Open http://localhost:8501.

The app checks for `models/model.keras` on startup and shows a clear error if it is missing, rather than failing later during prediction.

To retrain, point `dataset_path` in `train_model.py` at your dataset, then run:

```bash
python train_model.py
```

That writes `models/model.keras`, `models/class_names.json` and `models/history.json`.

## Project Structure

```
Currency-Note-Recognizer/
├── app.py                     Streamlit interface
├── train_model.py             Training entry point
├── utils/
│   ├── preprocessing.py       Dataset loading and augmentation
│   ├── train.py               Model construction and training loop
│   └── predict.py             Inference, plus a standalone batch script
├── models/
│   ├── model.keras
│   ├── class_names.json
│   └── history.json
├── requirements.txt
└── README.md
```

## Configuration

The dataset path is hard-coded in `train_model.py`. Change it before training elsewhere. The same applies to the `image_folder` path in the `__main__` block of `utils/predict.py`, which is a batch evaluation script and not used by the web app.

Epochs and batch size are set in `train_model.py`. Fifteen epochs with early stopping is a reasonable starting point. If validation accuracy plateaus early, unfreezing the last block of ResNet50 and training at a much lower learning rate is the usual next step.

## Limitations

The model distinguishes currency, not denomination, and not authenticity. It will not detect a counterfeit.

Performance depends on the photograph resembling the training data: a note held flat, reasonably lit, filling a decent portion of the frame. A note photographed at a steep angle or in dim light may be misclassified with high confidence, which is the failure mode to watch for. Low-confidence predictions are flagged in the interface, but a confident mistake cannot be caught that way.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

Educational project. No license file is included, so the default copyright applies.
