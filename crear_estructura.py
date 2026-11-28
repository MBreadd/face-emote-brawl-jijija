from pathlib import Path

CARPETAS = [
    "data/faces", "assets/emotes", "models", "notebooks", "src",
    "01_classification", "02_detection", "03_segmentation", "04_realtime_opencv",
]

README = """# Emotes por expresión (Computer Vision)

Detecta mi cara con la webcam, clasifica mi expresión y muestra un emote al lado
junto con la probabilidad de la predicción.

## Módulos
- `01_classification/`: CNN propia y transfer learning (accuracy, precision, recall, F1)
- `02_detection/`: detector de caras (YOLO) (IoU, mAP)
- `03_segmentation/`: U-Net, extra (IoU, Dice)
- `04_realtime_opencv/`: demo en vivo con la webcam (FPS)

## Resultados
(pendiente)

## Aviso sobre los emotes
(pendiente: ver sección de derechos antes de publicar)
"""

REQS = """torch
torchvision
ultralytics
opencv-python
numpy
pandas
matplotlib
scikit-learn
albumentations
"""

GITIGNORE = """cv-env/
__pycache__/
*.pyc
.ipynb_checkpoints/
data/
assets/emotes/
models/*.pt
models/*.onnx
"""

ARCHIVOS = {
    "README.md": README,
    "requirements.txt": REQS,
    ".gitignore": GITIGNORE,
    "src/__init__.py": "",
}

for carpeta in CARPETAS:
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    if not carpeta.startswith(("data", "assets")):
        (Path(carpeta) / ".gitkeep").touch()
    print(f"[carpeta] {carpeta}")

for ruta, contenido in ARCHIVOS.items():
    p = Path(ruta)
    if p.exists():
        print(f"[ya existe] {ruta}")
    else:
        p.write_text(contenido, encoding="utf-8")
        print(f"[creado] {ruta}")