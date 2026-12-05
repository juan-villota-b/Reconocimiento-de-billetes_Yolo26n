# Dataset

## Dataset necesario para el modelo incluido

El modelo YOLO26n de este repositorio se entrenó con **`billetes_det_v2`**, no únicamente con la exportación Roboflow de 936 imágenes.

| Campo | Valor |
|---|---|
| Nombre | `billetes_det_v2` |
| Imágenes | **14.963** |
| Instancias | **15.452** |
| Clases | **7 denominaciones COP** |
| Formato | YOLO detección; todas las etiquetas son cajas de 5 valores |
| Licencia declarada | **CC BY 4.0** |
| Paquete original | `billetes_det_v2.zip.bin` |
| Dataset Kaggle | `juandavid03/billetes-det-v2-payload` |
| URL | https://www.kaggle.com/datasets/juandavid03/billetes-det-v2-payload |

El dataset combina:

- `billetes_det_v1`: 14.261 imágenes y 6 denominaciones.
- Roboflow `billetes-y5vbu/billetes-7i64h` v8: 936 imágenes y 7 denominaciones, de las cuales se conservaron 702.
- Se excluyeron 234 imágenes nuevas del cuartil con mayor proporción de borde blanco.
- Los polígonos se convirtieron a cajas envolventes y las clases nuevas se remapearon al orden de v2.
- Las particiones de v1 se conservaron. Las imágenes nuevas se distribuyeron por minuto de captura mediante un hash determinista 70/15/15.

La descripción y licencia originales están en [`dataset-metadata.json`](dataset-metadata.json); las estadísticas completas están en [`billetes_det_v2.stats.json`](billetes_det_v2.stats.json).

## Obtenerlo en otro PC

Las imágenes y etiquetas no se incluyen en Git. Para evaluar o reentrenar se necesita una de estas opciones:

1. **Copiar la carpeta ya procesada** `data/processed/billetes_det_v2/` desde una instalación existente; o
2. **Obtener el paquete original** desde Kaggle o desde el proyecto de Optimización.

> **Acceso a Kaggle:** la URL pública sin autenticación respondió 404 durante la verificación. Puede ser un dataset privado. Iniciar sesión y solicitar acceso al propietario si es necesario. Si no tienes acceso, copia directamente `billetes_det_v2.zip.bin` o la carpeta procesada desde la instalación original. Para inferencia con los pesos incluidos no se necesita descargar el dataset.

La copia local auditada del paquete tiene:

```text
Archivo:  billetes_det_v2.zip.bin
Bytes:    1110479894
SHA-256:  7f6b0ef95a4c89eae5d0ce338397e252800051bfd3964d23b6d0a1d5939e9be7
```

Aunque usa la extensión `.bin`, es un archivo ZIP. Su contenido está en la raíz del archivo: `data.yaml`, `images/` y `labels/`.

### Preparación

1. Crear `data/processed/` si no existe; en Linux o macOS: `mkdir -p data/processed`.
2. Extraer el paquete como `data/processed/billetes_det_v2/`, o copiar allí la carpeta procesada existente.
3. Comprobar que `data.yaml` quede directamente en `data/processed/billetes_det_v2/data.yaml`, sin otro nivel de carpetas.
4. Ejecutar desde la raíz del repositorio:

   ```bash
   python scripts/validate_dataset.py
   ```

La estructura esperada es:

```text
data/processed/billetes_det_v2/
├── data.yaml
├── stats.json
├── manifest_v2.csv
├── excluded_white.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

## Particiones

| Partición | Imágenes | Etiquetas | Instancias | Imágenes nuevas Roboflow |
|---|---:|---:|---:|---:|
| `train` | 10.322 | 10.322 | 10.713 | 490 |
| `val` | 2.265 | 2.265 | 2.316 | 67 |
| `test` | 2.376 | 2.376 | 2.423 | 145 |
| **Total** | **14.963** | **14.963** | **15.452** | **702** |

## Orden de clases

Este orden coincide con `data.yaml`, con los pesos incluidos y con `models/train_meta.json`. **No debe cambiarse.**

| ID v2 | Denominación COP | Train | Val | Test | Total |
|---:|---|---:|---:|---:|---:|
| 0 | 100.000 | 1.647 | 361 | 409 | 2.417 |
| 1 | 5.000 | 1.793 | 368 | 360 | 2.521 |
| 2 | 50.000 | 2.086 | 444 | 540 | 3.070 |
| 3 | 10.000 | 1.955 | 405 | 410 | 2.770 |
| 4 | 2.000 | 1.534 | 398 | 306 | 2.238 |
| 5 | 20.000 | 1.575 | 328 | 374 | 2.277 |
| 6 | 1.000 | 123 | 12 | 24 | 159 |
| **Total** | | **10.713** | **2.316** | **2.423** | **15.452** |

### Diferencia con la exportación Roboflow cruda

La exportación `billetes-y5vbu` tiene otro orden de clases. La correspondencia usada durante la fusión fue:

| ID Roboflow | Denominación | ID v2 |
|---:|---|---:|
| 0 | 1.000 | 6 |
| 1 | 10.000 | 3 |
| 2 | 100.000 | 0 |
| 3 | 2.000 | 4 |
| 4 | 20.000 | 5 |
| 5 | 5.000 | 1 |
| 6 | 50.000 | 2 |

No uses el `data.yaml` crudo para evaluar los pesos sin hacer este remapeo: las predicciones quedarían asociadas a denominaciones incorrectas.

## Fuente Roboflow adicional

La fuente pública usada para agregar la denominación de 1.000 COP y aumentar la resolución fue:

- **Proyecto:** `billetes-y5vbu/billetes-7i64h`, versión 8.
- **URL:** https://universe.roboflow.com/billetes-y5vbu/billetes-7i64h/dataset/8.
- **Licencia declarada:** Public Domain.
- **Contenido:** 936 imágenes, 1.187 objetos; 384 filas con caja y 803 con polígono.
- **Particiones originales:** 643 train, 153 valid y 140 test.

La copia cruda se conserva fuera del repositorio activo como respaldo de procedencia. No es necesaria para inferencia, evaluación o reentrenamiento con `billetes_det_v2`. El paquete procesado es la ruta de réplica soportada; reconstruir v2 desde cero requeriría además v1 y los scripts de fusión del proyecto de Optimización.

## Versionado

- Se versionan esta guía, `dataset-metadata.json` y `billetes_det_v2.stats.json`.
- `data/raw/`, `data/processed/` y `data/cache/` están ignorados por Git.
- Un clon nuevo siempre debe obtener el dataset por separado para evaluar o entrenar. Los pesos incluidos sí permiten inferencia inmediata después de instalar dependencias.
