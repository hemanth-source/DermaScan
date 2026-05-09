from django import forms

class UploadImageForm(forms.Form):
    image = forms.ImageField(label="Upload skin image (dermoscopic or smartphone photo)")
