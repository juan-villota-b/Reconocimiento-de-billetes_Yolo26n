# Modelo

Esta carpeta está reservada para los artefactos finales de inferencia.

**Estado actual:** todavía no hay pesos entrenados en el proyecto. Por tanto, el repositorio permite preparar el dataset y reproducir el entrenamiento, pero todavía no ofrece inferencia con un modelo propio.

Cuando termine un entrenamiento validado:

1. Copiar el mejor checkpoint como `models/best.pt`.
2. Documentar en `models/model_card.md` la versión de Ultralytics, el dataset, la semilla, los hiperparámetros, las métricas por clase y las limitaciones.
3. Si se genera una exportación ONNX verificada, guardarla como `models/best.onnx`.

Solo `best.pt`, `best.onnx`, `README.md` y `model_card.md` son elegibles para Git en esta carpeta. Los checkpoints intermedios y demás resultados permanecen en `runs/`, que está ignorado.

> GitHub no acepta archivos individuales de más de 100 MiB. Si un artefacto supera ese límite, se debe publicar en GitHub Releases o mediante Git LFS y enlazar aquí; no se debe forzar dentro del historial de Git.
