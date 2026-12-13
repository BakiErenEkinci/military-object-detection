"""Ortak arayüz sözleşmesi (Faz 0'da sabitlendi). B ve C bu imzalara göre çalışır."""
from pathlib import Path


def load_model(weights: str | Path = "models/best.pt", device: str | None = None):
    """YOLO modelini yükler. device=None ise GPU varsa GPU, yoksa CPU."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if device:
        model.to(device)
    return model


def predict(model, source, conf: float = 0.25, imgsz: int = 640, **kwargs):
    """Tek resim / klasör / video için çıkarım; Ultralytics Results listesi döner."""
    return model.predict(source=source, conf=conf, imgsz=imgsz, **kwargs)
