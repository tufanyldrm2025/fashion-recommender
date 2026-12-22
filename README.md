# Fashion Recommender System

A visual fashion recommendation app. Upload a product image and retrieve visually similar items from a catalogue.

[Hugging Face model and feature files](https://huggingface.co/tufanyldrm1989/fashion-recommender-model) · [Dataset source](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

## Features

- Extracts image features with an ImageNet-pretrained ResNet50 model.
- Uses global max pooling to create a 2,048-dimensional feature vector.
- Normalizes feature vectors and searches with scikit-learn `NearestNeighbors`.
- Displays up to five similar catalogue items in a Streamlit interface.
- Downloads the model and feature files from Hugging Face when they are not available locally.

## How it works

1. The uploaded image is converted to RGB and resized to 224 × 224.
2. ResNet50 extracts its visual features.
3. The feature vector is normalized.
4. A nearest-neighbor index retrieves the closest catalogue images.
5. Streamlit displays the recommendations.

The pretrained ResNet50 is used as a feature extractor. The app does not train the network during a recommendation request.

## Requirements

- Python 3.11 is recommended by the project.
- Dependencies listed in `requirements.txt`.
- The catalogue image files must be available in the `images/` directory.

## Run locally

```bash
git clone https://github.com/tufanyldrm2025/fashion-recommender.git
cd fashion-recommender
python -m venv .venv
```

Activate the environment, then install and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\\Scripts\\activate`. On macOS or Linux, use `source .venv/bin/activate`.

If the app reports that no catalogue images were found, extract the repository's `images.zip` beside `app.py` so that the `images/` directory exists. The model and feature files can be downloaded from the linked Hugging Face repository.

## Model and dataset

The catalogue is based on the [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) dataset. This repository uses a 3,000-image subset.

The model repository contains the feature extractor and supporting files used by the app:
- `resnet50_feature_extractor.keras`
- `Images_features.pkl`
- `filenames.pkl`

## Screenshots

Screenshots are not currently embedded in this README. Add genuine application screenshots to the repository and embed them here when available.

## Limitations

Recommendations are based on visual similarity, not product metadata, price, availability, or personal preferences. Similar-looking products are not necessarily identical or interchangeable.

## License and dataset terms

Review the license and usage terms of the source dataset and model artifacts before redistribution or commercial use.