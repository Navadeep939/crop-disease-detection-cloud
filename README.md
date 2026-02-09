# Crop Disease Detection (Django)

## Quick start
1. `python3 manage.py migrate`
2. `python3 manage.py createsuperuser`
3. `python3 manage.py runserver`
4. Open `http://127.0.0.1:8000/` and log in.

## Model setup
Drop your trained Keras model at `models/crop_disease_model.h5`.

Optional: add class labels (one per line) in `models/labels.txt`.

If you want predictions to run, install the dependencies:
`pip install tensorflow pillow numpy`

Update `core/model.py` if your labels or preprocessing differ.
