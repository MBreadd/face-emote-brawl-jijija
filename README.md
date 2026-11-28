# Expression Emote CV

Proyecto de Computer Vision: la cámara detecta mi cara, un modelo clasifica mi
expresión y el programa muestra al lado un emote acorde, con la probabilidad de la
predicción.

```
        ┌──────────────┐
        │              │      [ emote ]
        │   mi cara    │
        │              │
        └──────────────┘
        feliz 87%
```

> **Estado:** en desarrollo. Captura de datos lista; entrenamiento y demo en curso.

## Demo

(pendiente: GIF de la demo en vivo)

## ¿Cómo funciona?

1. **Detección de la cara** con un detector de caras (primero uno simple de OpenCV;
   luego un YOLO propio).
2. **Clasificación de la expresión** con una CNN (Convolutional Neural Network)
   propia y con transfer learning (MobileNetV2).
3. **Emote** según la expresión, con un estado "incierto" si la confianza es baja.
4. **Tiempo real** con la webcam usando OpenCV.

Expresiones: `feliz`, `enojado`, `sorprendido`, `triste`, `neutral`.

## Módulos y estado

| Módulo | Carpeta | Estado |
|---|---|---|
| Captura de datos | `01_classification/capturar.py` | Listo |
| Clasificación (CNN propia + transfer learning) | `01_classification/` | Pendiente |
| Detección de caras (YOLO: You Only Look Once) | `02_detection/` | Pendiente |
| Segmentación (U-Net, extra) | `03_segmentation/` | Pendiente |
| Demo en tiempo real | `04_realtime_opencv/` | Pendiente |

## Datos

Fotos propias tomadas con la webcam, separadas por **sesiones** (distinta luz y
momento del día). La última sesión se reserva como conjunto de prueba, para no
inflar el accuracy con fotos casi idénticas. Las fotos **no se publican** por
privacidad.

## Resultados

(pendiente)

| Modelo | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| CNN propia | - | - | - | - |
| MobileNetV2 (transfer learning) | - | - | - | - |

| Detector | IoU (Intersection over Union) | mAP (mean Average Precision) |
|---|---|---|
| YOLO | - | - |

Rendimiento en vivo: (pendiente) FPS (frames per second).

## Cómo correrlo

```powershell
py -3.12 -m venv cv-env
cv-env\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics "opencv-python<5" numpy pandas matplotlib scikit-learn albumentations
```

Capturar fotos (desde la carpeta raíz del proyecto; teclas 1 a 5 para elegir
expresión, 0 para pausar, q para salir):

```powershell
python 01_classification\capturar.py sesion1
```

## Estructura

```
assets/emotes/       emotes mostrados en pantalla
01_classification/   captura y clasificación
02_detection/        detector de caras
03_segmentation/     U-Net (extra)
04_realtime_opencv/  demo con la webcam
src/                 código compartido
models/              modelos entrenados
notebooks/           exploración
```

## Aviso: contenido hecho por un fan

Este es un proyecto personal, sin fines de lucro y no comercial. Los emotes
utilizados pertenecen a **Supercell** (Brawl Stars) y **no** están cubiertos por
ninguna licencia de este repositorio; solo el código es mío.

**ES:** Este contenido es no oficial y hecho por un fan. No está afiliado,
respaldado, patrocinado ni aprobado específicamente por Supercell, y Supercell no
se hace responsable de él. Más información en la política de contenido de fans de
Supercell: www.supercell.com/fan-content-policy

**EN:** This is unofficial, fan-made content. It is not affiliated with, endorsed,
sponsored, or specifically approved by Supercell, and Supercell takes no
responsibility for it. See Supercell's Fan Content Policy:
www.supercell.com/fan-content-policy