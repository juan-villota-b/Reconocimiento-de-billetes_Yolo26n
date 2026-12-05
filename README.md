# Detección de billetes colombianos con YOLO26n

Proyecto de Teoría de Aprendizaje de Máquina (TAM) para detectar siete denominaciones de billetes colombianos. Incluye los pesos entrenados en PyTorch y ONNX, sus métricas, el dataset documentado y utilidades para evaluar o repetir el entrenamiento en otro PC.

> **Estado actual:** el detector y sus artefactos sí están incluidos. La aplicación, el agente conversacional, el conteo temporal y la autenticación de billetes no forman parte de este repositorio.

## Modelo incluido

| Campo | Valor |
|---|---|
| Arquitectura | YOLO26n, detección |
| Pesos PyTorch | `models/billetes_yolo26n_best.pt` |
| Exportación ONNX | `models/billetes_yolo26n.onnx` |
| Dataset de entrenamiento | `billetes_det_v2`: 14.963 imágenes |
| Entrada | 640 × 640 |
| Entrenamiento | 50 épocas, batch 32, semilla 42 |
| Versión original de Ultralytics | 8.4.220 |
| Parámetros | 2.536.802 |
| Clases | 1.000, 2.000, 5.000, 10.000, 20.000, 50.000 y 100.000 COP |

Las métricas, hashes, limitaciones y el orden exacto de clases están en [`models/model_card.md`](models/model_card.md).

## Replicar en otro PC

### 1. Clonar y crear el entorno

Requisitos: Git y **Python 3.12** (versión usada para verificar los artefactos).

```bash
git clone <URL_DEL_REPOSITORIO>
cd tam-billetes-agente
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En Windows, crear el entorno con `py -3.12 -m venv .venv` y activarlo con `.venv\Scripts\Activate.ps1`. Ejecutar los demás comandos desde la raíz del repositorio con el entorno activo.

### 2. Probar el modelo incluido

**No hace falta descargar el dataset para hacer inferencia.**

Con PyTorch:

```bash
yolo detect predict \
  model=models/billetes_yolo26n_best.pt \
  source=/ruta/a/imagen.jpg \
  imgsz=640 \
  conf=0.25 \
  device=cpu
```

Con ONNX Runtime:

```bash
yolo detect predict \
  model=models/billetes_yolo26n.onnx \
  source=/ruta/a/imagen.jpg \
  imgsz=640 \
  conf=0.25 \
  device=cpu
```

Cambiar `device=cpu` por `device=0` para usar una GPU CUDA compatible. Los archivos de salida de Ultralytics se guardan en `runs/`, ignorado por Git.

### 3. Descargar el dataset solo para evaluar o reentrenar

Seguir [`data/README.md`](data/README.md). La copia procesada debe quedar así:

```text
data/processed/billetes_det_v2/
├── data.yaml
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

La notación `{train,val,test}` representa tres carpetas; no es una carpeta literal.

El paquete ocupa aproximadamente 1,1 GB y puede requerir acceso al dataset privado de Kaggle. Como alternativa, copiar la carpeta procesada desde otra instalación.

Validar los 14.963 pares imagen-etiqueta:

```bash
python scripts/validate_dataset.py
```

### 4. Evaluar los pesos incluidos

Generar la configuración con rutas del PC actual:

```bash
python scripts/train.py --prepare-only
```

Ese comando valida el dataset y crea `data/cache/billetes_det_v2.local.yaml`. Después, evaluar el test:

```bash
yolo detect val \
  model=models/billetes_yolo26n_best.pt \
  data=data/cache/billetes_det_v2.local.yaml \
  split=test \
  imgsz=640 \
  batch=32 \
  device=cpu
```

Usar `device=0` si hay GPU. La evaluación completa en CPU puede tardar considerablemente.

### 5. Repetir el entrenamiento original

```bash
python scripts/train.py \
  --model yolo26n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 32 \
  --workers 4 \
  --seed 42 \
  --device 0 \
  --name billetes_yolo26n_e50
```

- El primer uso puede descargar `yolo26n.pt` desde Ultralytics.
- Los resultados se escriben en `runs/billetes_yolo26n_e50/`.
- Si la memoria no alcanza, reducir `--batch`; esto cambia la dinámica del entrenamiento y debe registrarse.
- Para CPU usar `--device cpu`, aunque el entrenamiento será mucho más lento.
- No sobrescribir los pesos de referencia incluidos. Publicar un modelo nuevo solo después de evaluarlo y documentarlo.

## Métricas originales

| Partición | mAP50-95 | mAP50 | Precisión | Recall |
|---|---:|---:|---:|---:|
| Validación | 0,9354 | 0,9923 | 0,9864 | 0,9883 |
| Test | 0,9356 | 0,9985 | 0,9962 | 0,9905 |

Estas cifras provienen del `metrics.json` entregado con el modelo. Se verificó la carga e inferencia de los formatos PyTorch y ONNX, pero no se repitió aquí la evaluación completa de las 2.376 imágenes de test.

## Orden de clases: no cambiarlo

```text
0=100000, 1=5000, 2=50000, 3=10000, 4=2000, 5=20000, 6=1000
```

La exportación Roboflow cruda tiene otro orden. Usar su `data.yaml` directamente con estos pesos asignaría denominaciones incorrectas. El dataset procesado ya contiene el remapeo correcto; la correspondencia completa está en [`data/README.md`](data/README.md).

## Qué se guarda en Git

| Contenido | ¿Se versiona? | Motivo |
|---|---:|---|
| Pesos finales `.pt` y `.onnx` | Sí | Ocupan 15,3 MB en total y permiten inferencia inmediata |
| Métricas, metadatos y configuración histórica | Sí | Explican cómo se obtuvo el modelo |
| Código, scripts y documentación | Sí | Permiten reproducir el flujo |
| Estadísticas y metadatos del dataset | Sí | Permiten comprobar procedencia, licencia y conteos |
| Imágenes y etiquetas de `billetes_det_v2` | No | Se distribuyen como paquete separado de aproximadamente 1,1 GB |
| `runs/`, checkpoints intermedios y cachés | No | Son regenerables o dependen del PC |
| `.venv/` y secretos | No | Dependen del entorno o contienen credenciales |

Los artefactos están por debajo del límite de 100 MiB por archivo de GitHub; no necesitan Git LFS.

## Estructura

```text
.
├── data/
│   ├── README.md
│   ├── dataset-metadata.json
│   ├── billetes_det_v2.stats.json
│   ├── processed/             # dataset local; ignorado por Git
│   └── cache/                 # YAML local generado; ignorado
├── docs/
│   └── project-plan.md
├── models/
│   ├── README.md
│   ├── model_card.md
│   ├── args.yaml
│   ├── metrics.json
│   ├── train_meta.json
│   ├── billetes_yolo26n_best.pt
│   └── billetes_yolo26n.onnx
├── scripts/
│   ├── train.py
│   └── validate_dataset.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducibilidad y límites

- `models/args.yaml` conserva las rutas históricas de Kaggle como evidencia; no es una configuración portable. `scripts/train.py` genera una YAML local nueva.
- La semilla y el modo determinista reducen variabilidad, pero no garantizan resultados idénticos entre GPUs, PyTorch o sistemas operativos distintos.
- El entrenamiento original usó una Tesla T4, PyTorch 2.11.0+cu130 y duró 81,9 minutos. La verificación local de inferencia usó otro entorno y CPU.
- El detector reconoce denominaciones; **no determina autenticidad** ni garantiza conteo correcto de montones con oclusión. Esas fases permanecen en el [plan del proyecto](docs/project-plan.md).
