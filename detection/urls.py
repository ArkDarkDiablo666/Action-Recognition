from django.urls import path, include

from .views import ActionDetectAPI

urlpatterns = [
    path("detect/", ActionDetectAPI.as_view(), name="action-detect"),
]
