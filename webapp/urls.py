from django.urls import path
from . import views

app_name = "webapp"
urlpatterns = [
    path('', views.index, name='index'),
    path('result/', views.result, name='result'),
    path('api/predict/', views.api_predict, name='api_predict'),
]
