import os
from django.shortcuts import render, redirect
from django.conf import settings
from django.http import JsonResponse
from .forms import UploadImageForm
from .models import UploadedImage
from PIL import Image
import ml

# Lazy model loader
def get_model():
    model = getattr(ml, '_served_model', None)
    device = getattr(ml, '_served_device', None)
    model_path = os.path.join(settings.BASE_DIR, 'saved_models', 'best_model.pth')

    if model is None:
        try:
            model, device = ml.inference.load_model(model_path)
            ml._served_model = model
            ml._served_device = device
            print("Model loaded")
        except Exception as e:
            print("Model load error:", e)
            model = None

    return model, device


def index(request):
    if request.method == 'POST':
        form = UploadImageForm(request.POST, request.FILES)
        if form.is_valid():
            obj = UploadedImage.objects.create(
                image=form.cleaned_data['image']
            )
            # ✅ correct redirect with pk
            return redirect('webapp:result', pk=obj.id)
    else:
        form = UploadImageForm()

    return render(request, 'webapp/index.html', {'form': form})


# ✅ MUST accept pk
def result(request, pk):
    try:
        obj = UploadedImage.objects.get(id=pk)
    except UploadedImage.DoesNotExist:
        return redirect('webapp:index')

    imgpath = os.path.join(settings.MEDIA_ROOT, obj.image.name)
    pil_img = Image.open(imgpath).convert('RGB')

    model, device = get_model()
    if model is None:
        return render(request, 'webapp/result.html', {
            'error': 'Model not available'
        })

    res = ml.inference.predict(model, device, pil_img)

    return render(request, 'webapp/result.html', {
        'image_url': settings.MEDIA_URL + obj.image.name,
        'result': res
    })


def api_predict(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST an image'}, status=400)

    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)

    pil_img = Image.open(request.FILES['image']).convert('RGB')

    model, device = get_model()
    if model is None:
        return JsonResponse({'error': 'Model not loaded'}, status=500)

    res = ml.inference.predict(model, device, pil_img)
    return JsonResponse(res)
