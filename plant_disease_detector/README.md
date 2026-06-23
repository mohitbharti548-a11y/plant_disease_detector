# 🌿 Plant Disease Detector

A computer vision app that identifies plant diseases from a leaf photo using transfer learning (MobileNetV2), deployed as a live Streamlit demo.

**🔗 Live demo:** *\[add your Streamlit Cloud link here after deploying]*

!\[demo screenshot](docs/demo\_screenshot.png)

<!-- Replace with an actual screenshot or GIF of the app once you've deployed it -->

## Problem

Farmers and home gardeners often can't identify plant diseases early enough to treat them. This tool takes a photo of a leaf and instantly flags the likely disease and confidence score, enabling faster intervention.

## How it works

1. **Dataset:** [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) — \~54,000 labeled leaf images across 38 disease/healthy classes.
2. **Model:** MobileNetV2 (pretrained on ImageNet) with a custom classification head, fine-tuned on PlantVillage.
3. **App:** Streamlit interface — upload an image, get a prediction with confidence score and top-3 alternatives.

## Results

|Metric|Score|
|-|-|
|Validation Accuracy|*91.0 %*|
|Classes|15|
|Training images|\~43,000|

*Add a confusion matrix or sample predictions screenshot here once trained — recruiters notice this.*

## Project structure

```
plant-disease-detector/
├── app.py                  # Streamlit app (live demo)
├── src/
│   └── train\_model.py      # Model training script
├── model/
│   ├── plant\_disease\_model.h5
│   └── class\_indices.json
├── notebooks/               # EDA / experimentation notebooks
├── requirements.txt
└── README.md
```

## Run locally

```bash
git clone https://github.com/<your-username>/plant-disease-detector.git
cd plant-disease-detector
pip install -r requirements.txt

# Train (optional — or use the provided trained model)
python src/train\_model.py

# Launch the app
streamlit run app.py
```

## Deploy your own live link (free)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Select this repo, set the entry point to `app.py`, click Deploy.
4. Copy the live URL into this README and your resume.

## Tech stack

`Python` · `TensorFlow/Keras` · `MobileNetV2` · `Streamlit` · `NumPy` · `Pillow`

## Future improvements

* Add Grad-CAM visualization to show which leaf regions drove the prediction
* Support batch uploads
* Expand to more crop types beyond PlantVillage's coverage

