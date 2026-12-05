# Modelo incluido

El detector entrenado **YOLO26n v2** y todos los artefactos entregados en la carpeta de origen están copiados aquí:

| Archivo | Contenido |
|---|---|
| `billetes_yolo26n_best.pt` | Mejor checkpoint PyTorch |
| `billetes_yolo26n.onnx` | Exportación ONNX para inferencia |
| `metrics.json` | Métricas originales de validación y test |
| `train_meta.json` | Dataset, hiperparámetros, entorno y hashes |
| `args.yaml` | Configuración histórica del entrenamiento en Kaggle |
| `model_card.md` | Clases, métricas, verificación y limitaciones |

Los pesos suman 15,3 MB y sí se versionan con Git. Sus hashes se verificaron después de copiarlos; la fuente original no se modificó.

## Uso

Las instrucciones de inferencia están en el [`README.md`](../README.md) principal. La ficha técnica está en [`model_card.md`](model_card.md).

`args.yaml` contiene rutas `/kaggle/...` como evidencia del entrenamiento original. **No es una configuración portable.** Para evaluar o reentrenar, `scripts/train.py --prepare-only` genera `data/cache/billetes_det_v2.local.yaml` con las rutas del PC actual.

## Nuevas versiones

- Los checkpoints intermedios y resultados permanecen en `runs/`, ignorado por Git.
- No sobrescribir los artefactos de referencia sin conservar sus hashes y métricas.
- Publicar una nueva versión solo después de validarla y actualizar la ficha del modelo.
- `.gitignore` permite explícitamente los artefactos de esta versión, no cualquier archivo que aparezca en `models/`.
- Si un archivo futuro supera 100 MiB, distribuirlo mediante GitHub Releases o Git LFS en lugar de forzarlo en el historial.
