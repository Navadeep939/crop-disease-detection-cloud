from django.contrib.auth.decorators import login_required
from django.core.files.uploadedfile import UploadedFile
from django.shortcuts import redirect, render

try:
    import tensorflow as tf
except Exception:
    tf = None

from .model import predict_disease  # noqa: E402


def home(request):
    return redirect('login')


@login_required
def upload(request):
    """
    CNN-based prediction using the TensorFlow model in models/crop_disease_model.h5.
    """
    if request.method == 'POST':
        image_file = request.FILES.get('image')
        if not isinstance(image_file, UploadedFile):
            request.session['error'] = 'Please upload an image file.'
            request.session['prediction'] = None
            request.session['confidence'] = None
        else:
            try:
                prediction, confidence = predict_disease(image_file.read())
                request.session['prediction'] = prediction
                request.session['confidence'] = confidence
                request.session['error'] = None
            except Exception as exc:
                request.session['prediction'] = None
                request.session['confidence'] = None
                request.session['error'] = f'Prediction failed: {exc}'

        return redirect('output')

    return render(request, 'upload.html')


@login_required
def output(request):
    prediction = request.session.get('prediction')
    confidence = request.session.get('confidence')
    error = request.session.get('error')

    return render(
        request,
        'output.html',
        {
            'prediction': prediction,
            'confidence': confidence,
            'error': error,
        },
    )


__all__ = ["home", "upload", "output", "tf"]
