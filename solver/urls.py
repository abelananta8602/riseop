from django.urls import path
from . import views

urlpatterns = [
    path('grafik/', views.grafik, name='grafik'),
    path('simpleks/', views.simpleks, name='simpleks'),
    path('transportasi/', views.metode_transportasi, name='transportasi'),
    path('penugasan/', views.metode_penugasan, name='penugasan'),
    path('history/', views.history, name='history'),
]