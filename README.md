# Detección y conteo de billetes colombianos

Proyecto de Teoría de Aprendizaje de Máquina (TAM) orientado a detectar billetes colombianos y, posteriormente, contarlos y comunicar el resultado a personas ciegas o con baja visión.

> **Estado actual:** el repositorio contiene el plan, las utilidades para validar el dataset y reproducir un baseline con YOLOv8n. Todavía no contiene pesos entrenados, aplicación, agente conversacional ni resultados experimentales.

## Replicar en otro PC

### 1. Clonar y crear el entorno

Requisitos: Git y **Python 3.11** (recomendado para compatibilidad con PyTorch y Ultralytics).

```bash
git clone <URL_DEL_REPOSITORIO>
cd tam-billetes-agente
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Windows, crear el entorno con `py -3.11 -m venv .venv` y activarlo con `.venv\Scripts\Activate.ps1`. Los demás comandos se ejecutan desde la raíz del repositorio con ese entorno activo.

### 2. Descargar el dataset

Las imágenes no se guardan en Git porque el dataset completo supera 1 GB. Seguir las instrucciones de fuente, licencia y descarga en [`data/README.md`](data/README.md).

La estructura local esperada es:

```text
data/raw/colombian-bills/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Validar que las imágenes, etiquetas, clases y cajas sean consistentes:

```bash
python scripts/validate_dataset.py
```

El comando termina con código distinto de cero y no entrena si encuentra errores.

### 3. Reproducir el baseline

```bash
python scripts/train.py \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --seed 42
```

- El primer uso puede descargar automáticamente `yolov8n.pt` desde Ultralytics.
- Si la memoria de la GPU no alcanza, reducir `--batch`, por ejemplo a `8` o `4`.
- Para seleccionar explícitamente CPU o una GPU: `--device cpu` o `--device 0`.
- Los resultados se escriben en `runs/baseline-yolov8n-640/`; esa carpeta está ignorada por Git.
- El script genera `data/cache/colombian-bills.local.yaml` con rutas absolutas propias del PC. Ese archivo es local y no se versiona.

Para comprobar la preparación sin importar Ultralytics ni entrenar:

```bash
python scripts/train.py --prepare-only
```

### 4. Evaluar y publicar el mejor modelo

Evaluar el checkpoint antes de convertirlo en el modelo del repositorio:

```bash
yolo detect val \
  model=runs/baseline-yolov8n-640/weights/best.pt \
  data=data/cache/colombian-bills.local.yaml
```

Si el experimento cambió de nombre o Ultralytics creó un sufijo para evitar sobrescribirlo, ajustar la ruta anterior. Después:

1. Copiar el checkpoint validado como `models/best.pt`.
2. Crear `models/model_card.md` con configuración, métricas y limitaciones.
3. Confirmar con `git status` que solo el artefacto final se agregará, no la carpeta `runs/`.

Probar inferencia sobre una imagen:

```bash
yolo detect predict \
  model=models/best.pt \
  source=/ruta/a/imagen.jpg \
  imgsz=640 \
  conf=0.25
```

`models/best.pt` todavía no está incluido; este último comando funcionará cuando se agregue un modelo entrenado. Consultar [`models/README.md`](models/README.md).

## Qué se guarda en Git

| Contenido | ¿Se versiona? | Motivo |
|---|---:|---|
| Código, scripts y este README | Sí | Son necesarios para reproducir el proyecto |
| Configuración y documentación del dataset | Sí | Explican fuente, clases y preparación |
| Imágenes, etiquetas y archivos ZIP | No | Son archivos voluminosos y se descargan por separado |
| `models/best.pt` o `models/best.onnx` documentados | Sí, dentro de los límites de Git | Son los artefactos finales de inferencia |
| Checkpoints intermedios y `runs/` | No | Son resultados regenerables de cada experimento |
| `.venv/`, cachés, secretos y configuración local | No | Dependen del PC o contienen información privada |

GitHub no admite archivos individuales de más de 100 MiB. Un modelo que supere ese límite debe distribuirse con Git LFS o GitHub Releases, nunca forzándolo en el historial.

## Estructura

```text
.
├── data/
│   ├── README.md              # fuente, licencia y preparación del dataset
│   ├── raw/                   # datos locales; ignorado por Git
│   └── cache/                 # configuración local generada; ignorada
├── docs/
│   └── project-plan.md        # alcance, hipótesis y cronograma
├── models/
│   └── README.md              # política para pesos finales
├── scripts/
│   ├── train.py               # validación, configuración y entrenamiento
│   └── validate_dataset.py    # comprobaciones de integridad YOLO
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducibilidad y límites

- El baseline usa YOLOv8n, entrada de 640 px y semilla 42. La semilla y el modo determinista reducen variabilidad, pero no garantizan resultados bit a bit idénticos entre versiones de dependencias, GPUs o sistemas operativos.
- Para comparaciones experimentales, registrar la versión instalada con `python -m pip freeze`, las métricas por clase y las condiciones de captura; no solo el mAP global.
- El detector no determina autenticidad. El alcance es localización y denominación; el conteo con tracking, el agente y la aplicación pertenecen a fases posteriores del [plan del proyecto](docs/project-plan.md).
