# Dataset de procedencia (opcional)

> **No necesitas este dataset para usar el modelo.** Los pesos incluidos ya están entrenados y permiten inferencia inmediata. Esta carpeta conserva únicamente la documentación y los metadatos del conjunto con el que se obtuvo el detector.

## Resumen

El modelo YOLO26n se entrenó con **`billetes_det_v2`**:

| Campo | Valor |
|---|---|
| Imágenes | **14.963** |
| Instancias | **15.452** |
| Clases | **7 denominaciones COP** |
| Formato | YOLO detección; cajas de 5 valores |
| Licencia declarada | **CC BY 4.0** |
| Paquete original | `billetes_det_v2.zip.bin` |
| Dataset Kaggle | `juandavid03/billetes-det-v2-payload` |
| URL | https://www.kaggle.com/datasets/juandavid03/billetes-det-v2-payload |

El dataset combina:

- `billetes_det_v1`: 14.261 imágenes y 6 denominaciones.
- Roboflow `billetes-y5vbu/billetes-7i64h` v8: 936 imágenes, de las cuales se conservaron 702.
- Se excluyeron 234 imágenes del cuartil con mayor proporción de borde blanco.
- Los polígonos se convirtieron a cajas y las clases se remapearon al orden de v2.
- Las particiones de v1 se conservaron; las imágenes nuevas se separaron por minuto de captura con un hash determinista 70/15/15.

La descripción y licencia originales están en [`dataset-metadata.json`](dataset-metadata.json). Las estadísticas completas están en [`billetes_det_v2.stats.json`](billetes_det_v2.stats.json).

## Particiones

| Partición | Imágenes | Instancias | Imágenes nuevas Roboflow |
|---|---:|---:|---:|
| `train` | 10.322 | 10.713 | 490 |
| `val` | 2.265 | 2.316 | 67 |
| `test` | 2.376 | 2.423 | 145 |
| **Total** | **14.963** | **15.452** | **702** |

## Orden de clases

Este es el orden incorporado en los pesos y en `data.yaml`. **No debe cambiarse.**

| ID | Denominación COP | Train | Val | Test | Total |
|---:|---|---:|---:|---:|---:|
| 0 | 100.000 | 1.647 | 361 | 409 | 2.417 |
| 1 | 5.000 | 1.793 | 368 | 360 | 2.521 |
| 2 | 50.000 | 2.086 | 444 | 540 | 3.070 |
| 3 | 10.000 | 1.955 | 405 | 410 | 2.770 |
| 4 | 2.000 | 1.534 | 398 | 306 | 2.238 |
| 5 | 20.000 | 1.575 | 328 | 374 | 2.277 |
| 6 | 1.000 | 123 | 12 | 24 | 159 |
| **Total** | | **10.713** | **2.316** | **2.423** | **15.452** |

### Diferencia con Roboflow crudo

La exportación `billetes-y5vbu` tiene otro orden de clases:

| ID Roboflow | Denominación | ID v2 |
|---:|---|---:|
| 0 | 1.000 | 6 |
| 1 | 10.000 | 3 |
| 2 | 100.000 | 0 |
| 3 | 2.000 | 4 |
| 4 | 20.000 | 5 |
| 5 | 5.000 | 1 |
| 6 | 50.000 | 2 |

No uses el `data.yaml` crudo con los pesos incluidos sin remapear: las predicciones quedarían asociadas a denominaciones incorrectas.

## Si quieres inspeccionar el dataset

Las imágenes y etiquetas no están en Git. La copia procesada puede estar en `data/processed/billetes_det_v2/`, pero está ignorada y no se distribuye con el clon.

Para obtenerlo por separado:

1. Solicitar acceso al dataset de Kaggle; la URL pública sin autenticación respondió 404 durante la verificación y puede ser privado.
2. Como alternativa, copiar la carpeta procesada o el paquete `billetes_det_v2.zip.bin` desde una instalación existente.
3. Aunque el paquete usa extensión `.bin`, es un ZIP cuyo contenido está en la raíz: `data.yaml`, `images/` y `labels/`.

Copia local auditada:

```text
Archivo:  billetes_det_v2.zip.bin
Bytes:    1110479894
SHA-256:  7f6b0ef95a4c89eae5d0ce338397e252800051bfd3964d23b6d0a1d5939e9be7
```

La estructura procesada es:

```text
data/processed/billetes_det_v2/
├── data.yaml
├── stats.json
├── manifest_v2.csv
├── excluded_white.csv
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

La notación `{train,val,test}` representa tres carpetas; no es una carpeta literal.

## Fuente Roboflow adicional

- **Proyecto:** `billetes-y5vbu/billetes-7i64h`, versión 8.
- **URL:** https://universe.roboflow.com/billetes-y5vbu/billetes-7i64h/dataset/8.
- **Licencia declarada:** Public Domain.
- **Contenido:** 936 imágenes y 1.187 objetos; 384 filas con caja y 803 con polígono.
- **Particiones originales:** 643 train, 153 valid y 140 test.

La copia cruda se conserva fuera del repositorio activo como respaldo de procedencia. No es necesaria para usar el modelo.

## Versionado

- Se versionan esta guía, `dataset-metadata.json` y `billetes_det_v2.stats.json`.
- `data/raw/`, `data/processed/` y `data/cache/` están ignorados por Git.
- Para usar el modelo no hace falta descargar nada de esta carpeta.
