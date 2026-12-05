# Dataset

## Dataset activo

El baseline usa **billetes v8**, exportado en formato YOLOv8 desde Roboflow Universe:

| Campo | Valor |
|---|---|
| Workspace | `billetes-y5vbu` |
| Proyecto | `billetes-7i64h` |
| Versión | `8` |
| URL de descarga | https://universe.roboflow.com/billetes-y5vbu/billetes-7i64h/dataset/8 |
| Exportación auditada | 30 de agosto de 2025 |
| Licencia declarada por Roboflow | **Public Domain** |
| Imágenes | **936** |
| Objetos anotados | **1.187** |
| Clases | **7**: 1.000, 2.000, 5.000, 10.000, 20.000, 50.000 y 100.000 COP |
| Preprocesamiento | Orientación automática y eliminación de orientación EXIF |
| Aumentación de la exportación | Ninguna |

La licencia y los conteos anteriores provienen de los metadatos incluidos con la exportación y de la validación local. Conservar la URL de procedencia y revisar los términos vigentes antes de redistribuir el dataset.

> El plan original también cita *Colombian Bills Detection*, otro proyecto de Roboflow con 2.878 imágenes y 6 clases. **No es el dataset usado por este baseline.** Para replicarlo, descargar exactamente la versión enlazada arriba.

## Descargar en otro PC

1. Abrir la URL de la versión 8 y descargar el ZIP en formato **YOLOv8**. Roboflow puede solicitar una cuenta para la descarga; las credenciales y claves API son personales y no deben guardarse en el repositorio.
2. Crear `data/raw/` si no existe; en Linux o macOS: `mkdir -p data/raw`.
3. Extraer el ZIP.
4. Colocar o renombrar la carpeta resultante como `data/raw/colombian-bills/`, dentro de la raíz del clon.
5. Comprobar que `data.yaml` quede directamente dentro de esa carpeta, sin un nivel adicional como `colombian-bills/billetes-7i64h/data.yaml`.
6. Ejecutar desde la raíz:

   ```bash
   python scripts/validate_dataset.py
   ```

La estructura requerida es:

```text
data/raw/colombian-bills/
├── data.yaml
├── README.dataset.txt
├── README.roboflow.txt
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```

La notación `{images,labels}` representa las dos carpetas dentro de cada partición; no es una carpeta literal.

## Particiones y anotaciones

| Partición | Imágenes | Objetos | Filas con caja | Filas con polígono |
|---|---:|---:|---:|---:|
| `train` | 643 | 809 | 253 | 556 |
| `valid` | 153 | 200 | 66 | 134 |
| `test` | 140 | 178 | 65 | 113 |
| **Total** | **936** | **1.187** | **384** | **803** |

Distribución por denominación:

| ID | Denominación COP | Train | Valid | Test | Total |
|---:|---|---:|---:|---:|---:|
| 0 | 1.000 | 137 | 41 | 27 | 205 |
| 1 | 10.000 | 84 | 25 | 24 | 133 |
| 2 | 100.000 | 35 | 5 | 7 | 47 |
| 3 | 2.000 | 132 | 27 | 35 | 194 |
| 4 | 20.000 | 163 | 30 | 35 | 228 |
| 5 | 5.000 | 136 | 38 | 26 | 200 |
| 6 | 50.000 | 122 | 34 | 24 | 180 |
| **Total** | | **809** | **200** | **178** | **1.187** |

El archivo `data.yaml` conserva el orden de clases anterior. No debe reordenarse sin convertir también todas las etiquetas.

### Compatibilidad con detección

La exportación mezcla dos representaciones YOLO:

- `clase x_centro y_centro ancho alto` para cajas;
- `clase x1 y1 x2 y2 x3 y3 ...` para polígonos.

Los archivos de etiquetas usan un formato u otro, pero ningún archivo combina ambos. Ultralytics 8.3 convierte los polígonos a cajas envolventes al cargar un dataset de **detección**, por lo que se conserva la exportación original sin reescribir las etiquetas. El validador comprueba coordenadas, clases y geometría, y rechaza archivos que mezclen ambos formatos porque esa situación no es segura para el cargador de Ultralytics.

El baseline usa `yolov8n.pt`, no `yolov8n-seg.pt`. Para entrenar segmentación sería necesario revisar o completar primero las 384 anotaciones que solo contienen cajas.

## Integridad de la copia auditada

El ZIP original tenía 747.582.903 bytes y SHA-256:

```text
4b6510d65e08de060216bfb5d119c6bbe60d160ee8e766ccc30eb91c825b09c0
```

Se comparó su contenido completo con los 1.875 archivos extraídos: no hubo diferencias. Un ZIP descargado de nuevo puede tener otro hash por metadatos del contenedor; la validación de estructura, clases y anotaciones es la comprobación necesaria.

## Datos apartados

Los siguientes recursos no participan en el baseline y se retiraron de la carpeta activa sin borrarlos:

- Datasets de monedas de India, Sri Lanka y Perú: no corresponden al dominio COP y no tenían metadatos suficientes de fuente o licencia.
- *Original and counterfeit Colombian peso banknotes* de Mendeley: la descarga local está truncada. Aunque contiene datos recuperables, no se usará hasta obtener y validar una copia completa. Fuente original: https://doi.org/10.17632/tj8kvrbfz6.2.
- ZIP duplicado de Roboflow: la extracción validada es suficiente para trabajar.

`data/raw/`, `data/processed/` y `data/cache/` están ignorados por Git. Por tanto, un clon nuevo siempre debe descargar el dataset; este documento y los scripts sí quedan versionados.
