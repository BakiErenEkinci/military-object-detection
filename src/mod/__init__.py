"""Ortak arayüz sözleşmesi (Faz 0'da sabitlendi). B ve C bu imzalara göre çalışır."""
from pathlib import Path


def get_device(device: str | None = None) -> str:
    """Kullanılacak cihazı döner: verilmişse onu, yoksa CUDA varsa '0', yoksa 'cpu'."""
    if device is not None:
        return str(device)
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_model(weights: str | Path = "models/best.pt", device: str | None = None):
    """YOLO modelini yükler. device=None ise CUDA varsa GPU, yoksa CPU."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    model.to("cuda:0" if get_device(device) == "0" else get_device(device))
    return model


def predict(model, source, conf: float = 0.25, imgsz: int = 640, device: str | None = None, **kwargs):
    """Tek resim / klasör / video için çıkarım; Ultralytics Results listesi döner."""
    return model.predict(
        source=source,
        conf=conf,
        imgsz=imgsz,
        device=get_device(device),
        **kwargs,
    )
