# Modelo YOLO26n para billetes colombianos

Repositorio con un detector **ya entrenado** para reconocer siete denominaciones de billetes colombianos. Su propósito es que puedas descargar el modelo y usarlo en otro computador sin entrenar ni descargar el dataset.

> **Para inferencia solo necesitas este repositorio y sus dependencias.** El dataset se conserva únicamente como documentación opcional de procedencia.

## Qué incluye

| Archivo | Uso | Tamaño |
|---|---|---:|
| `models/billetes_yolo26n_best.pt` | Modelo PyTorch; opción principal | 5,46 MB |
| `models/billetes_yolo26n.onnx` | Modelo ONNX para ONNX Runtime | 9,87 MB |
| `models/model_card.md` | Clases, métricas y limitaciones | — |
| `models/metrics.json` | Métricas originales de validación y test | — |
| `models/train_meta.json` | Procedencia, hiperparámetros y hashes | — |
| `models/args.yaml` | Configuración histórica del entrenamiento | — |

El modelo detecta estas denominaciones:

```text
0=100000, 1=5000, 2=50000, 3=10000, 4=2000, 5=20000, 6=1000
```

No es necesario conocer este orden para usar el modelo: la clase y el nombre se obtienen juntos en cada resultado.

## Requisitos

- Git.
- Python **3.12** (versión usada para verificar el modelo).
- CPU, GPU NVIDIA opcional.
- Conexión a internet solo durante la instalación de dependencias.

El modelo funciona en CPU. Una GPU compatible puede reducir el tiempo de inferencia.

## Instalación en otro computador

```bash
git clone https://github.com/juan-villota-b/Reconocimiento-de-billetes_Yolo26n.git
cd Reconocimiento-de-billetes_Yolo26n
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` instala Ultralytics 8.4.220, PyTorch y ONNX Runtime. No se descarga ningún dataset.

## Usar el modelo sobre una imagen

### Opción 1: PyTorch

```bash
yolo predict \
  model=models/billetes_yolo26n_best.pt \
  source=/ruta/a/foto.jpg \
  imgsz=640 \
  conf=0.25 \
  save=True
```

### Opción 2: ONNX Runtime

```bash
yolo predict \
  model=models/billetes_yolo26n.onnx \
  source=/ruta/a/foto.jpg \
  imgsz=640 \
  conf=0.25 \
  save=True
```

La imagen con las cajas detectadas queda bajo `runs/detect/`. Ese resultado incluye la denominación y la confianza de cada billete.

Si la ruta contiene espacios, escribirla entre comillas:

```bash
source="/home/usuario/Mis fotos/billetes.jpg"
```

### Usar GPU o CPU

Por defecto Ultralytics elige el dispositivo disponible. Para forzar uno:

```bash
# GPU NVIDIA número 0
yolo predict model=models/billetes_yolo26n_best.pt source=/ruta/a/foto.jpg device=0

# CPU
yolo predict model=models/billetes_yolo26n_best.pt source=/ruta/a/foto.jpg device=cpu
```

## Usar otros tipos de entrada

La misma opción `source` acepta una carpeta, un video o la cámara:

```bash
# Todos los archivos de una carpeta
yolo predict model=models/billetes_yolo26n_best.pt source=/ruta/a/carpeta

# Video
yolo predict model=models/billetes_yolo26n_best.pt source=/ruta/a/video.mp4

# Cámara en vivo; cerrar la ventana para terminar
yolo predict model=models/billetes_yolo26n_best.pt source=0 show=True
```

## Usarlo desde Python

```python
from ultralytics import YOLO

model = YOLO("models/billetes_yolo26n_best.pt")
results = model.predict(
    source="/ruta/a/foto.jpg",
    imgsz=640,
    conf=0.25,
    device="cpu",
    save=True,
)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls.item())
        denomination = model.names[class_id]
        confidence = float(box.conf.item())
        coordinates = [round(value, 1) for value in box.xyxy[0].tolist()]
        print(denomination, f"{confidence:.3f}", coordinates)
```

Para usar el ONNX desde Python, cambiar únicamente la ruta:

```python
model = YOLO("models/billetes_yolo26n.onnx")
```

## Cómo interpretar la salida

- **Denominación:** nombre de clase asociado a cada caja, por ejemplo `20000`.
- **Confianza:** valor entre 0 y 1; subir `conf` muestra menos detecciones y bajar `conf` muestra más.
- **Coordenadas:** esquina superior izquierda e inferior derecha de la caja en píxeles.

El modelo devuelve detecciones independientes. No calcula el total de dinero, no cuenta objetos con seguimiento temporal y **no verifica autenticidad**.

## Estructura del repositorio

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   ├── README.md
│   ├── model_card.md
│   ├── billetes_yolo26n_best.pt
│   ├── billetes_yolo26n.onnx
│   ├── args.yaml
│   ├── metrics.json
│   └── train_meta.json
├── data/
│   ├── README.md                 # dataset opcional y procedencia
│   ├── dataset-metadata.json
│   └── billetes_det_v2.stats.json
└── docs/
    └── project-plan.md           # contexto del proyecto
```

Las imágenes del dataset no están en Git. La carpeta local `data/processed/` se ignora y **no es necesaria para ejecutar el modelo**.

## Dataset: opcional

No descargues el dataset si solo quieres usar el modelo. La información de procedencia, licencia, particiones y el hash del paquete está en [`data/README.md`](data/README.md).

El modelo reporta estas métricas en el conjunto de test original:

| mAP50-95 | mAP50 | Precisión | Recall |
|---:|---:|---:|---:|
| 0,9356 | 0,9985 | 0,9962 | 0,9905 |

Son cifras entregadas por el entrenamiento original; no se repitió aquí la evaluación completa. La ficha técnica completa está en [`models/model_card.md`](models/model_card.md).

## Problemas comunes

| Problema | Solución |
|---|---|
| `ModuleNotFoundError: ultralytics` | Activar `.venv` e instalar `requirements.txt` |
| Error al cargar el `.onnx` | Confirmar que ONNX Runtime quedó instalado en el mismo entorno |
| GPU no disponible | Usar `device=cpu`; la inferencia sigue funcionando |
| La imagen no se encuentra | Usar ruta absoluta o entre comillas |
| No aparecen cajas | Bajar `conf`, por ejemplo a `0.10`, y verificar que el billete sea visible |
| Inferencia lenta en CPU | Es esperable; usar una GPU o una imagen de entrada menor no cambia el modelo, pero puede afectar resultados |

## Límites

- Reconoce las siete denominaciones de la familia actual, pero no autentica billetes.
- No está diseñado para contar montones con oclusión ni para producir un total monetario.
- No incluye aplicación móvil, micrófono, voz, agente conversacional ni interfaz para personas ciegas.
- Antes de usar el modelo en una decisión financiera real, validar su comportamiento con imágenes y condiciones similares a las del uso previsto.
