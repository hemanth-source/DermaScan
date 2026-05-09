import os
from django.shortcuts import render, redirect
from django.urls import reverse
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
            imgfile = form.cleaned_data['image']
            obj = UploadedImage.objects.create(image=imgfile)
            return redirect(reverse('webapp:result') + f'?id={obj.id}')
    else:
        form = UploadImageForm()
    return render(request, 'webapp/index.html', {'form': form})

def result(request):
    img_id = request.GET.get('id')
    if not img_id:
        return redirect('webapp:index')
    try:
        obj = UploadedImage.objects.get(id=img_id)
    except UploadedImage.DoesNotExist:
        return redirect('webapp:index')
    imgpath = os.path.join(settings.MEDIA_ROOT, obj.image.name)
    pil_img = Image.open(imgpath).convert('RGB')

    model, device = get_model()
    if model is None:
        context = {'error': 'Model not available. Train and place saved_models/best_model.pth'}
        return render(request, 'webapp/result.html', context)

    res = ml.inference.predict(model, device, pil_img)
    # Add image url
    context = {
        'image_url': settings.MEDIA_URL + obj.image.name,
        'result': res
    }
    return render(request, 'webapp/result.html', context)

# Simple JSON API endpoint (POST image file) to integrate mobile/web clients
def api_predict(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST an image to this endpoint'}, status=400)
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)
    image_file = request.FILES['image']
    pil_img = Image.open(image_file).convert('RGB')
    model, device = get_model()
    if model is None:
        return JsonResponse({'error': 'Model not loaded'}, status=500)
    res = ml.inference.predict(model, device, pil_img)
    return JsonResponse(res)
