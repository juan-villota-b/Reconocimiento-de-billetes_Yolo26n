# Modelo preentrenado

Este directorio contiene el detector YOLO26n listo para usar. **No es necesario entrenar ni descargar el dataset.**

| Archivo | Uso |
|---|---|
| `billetes_yolo26n_best.pt` | Modelo principal para Ultralytics y PyTorch |
| `billetes_yolo26n.onnx` | Alternativa portable para ONNX Runtime |
| `model_card.md` | Clases, métricas, hashes y limitaciones |
| `metrics.json` | Métricas originales de validación y test |
| `train_meta.json` | Procedencia, hiperparámetros y hashes |
| `args.yaml` | Configuración histórica del entrenamiento |

Los dos archivos de pesos fueron verificados después de copiarlos y funcionan con inferencia en CPU.

## Uso rápido

Desde la raíz del repositorio, con el entorno instalado:

```bash
yolo predict \
  model=models/billetes_yolo26n_best.pt \
  source=/ruta/a/foto.jpg \
  imgsz=640 \
  conf=0.25 \
  save=True
```

Para usar ONNX:

```bash
yolo predict \
  model=models/billetes_yolo26n.onnx \
  source=/ruta/a/foto.jpg \
  imgsz=640 \
  conf=0.25 \
  save=True
```

Las instrucciones completas para otro computador, cámara, video y Python están en el [`README.md`](../README.md) principal.

## Clases

```text
0=100000
1=5000
2=50000
3=10000
4=2000
5=20000
6=1000
```

El orden está incorporado en ambos modelos. No se debe cargar un `data.yaml` con otro orden para interpretar los resultados.

## Metadatos históricos

`args.yaml`, `metrics.json` y `train_meta.json` se conservan como evidencia del modelo entregado. `args.yaml` contiene rutas `/kaggle/...` y no se usa para inferencia.

Los checkpoints intermedios, resultados de entrenamiento y datasets no forman parte de este directorio. Los pesos incluidos están por debajo de 100 MiB y se versionan directamente con Git.
