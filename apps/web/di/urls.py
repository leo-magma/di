from __future__ import annotations

from django.urls import path

from di import views

app_name = "di"

urlpatterns = [
    path("", views.overview, name="overview"),
    path("ingest/", views.ingest, name="ingest"),
    path("single/", views.single_name, name="single_name"),
    path("portfolio/", views.portfolio, name="portfolio"),
    path("dq/", views.data_quality, name="data_quality"),
    path("monitor/", views.model_monitor, name="model_monitor"),
]

