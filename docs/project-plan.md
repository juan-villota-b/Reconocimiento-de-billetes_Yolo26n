# Plan de proyecto — Sistema agéntico de clasificación y conteo de billetes colombianos para personas ciegas o con baja visión

**Curso:** Teoría de Aprendizaje de Máquina (TAM)  
**Autor:** Juan David — Ingeniería Electrónica, UNAL  
**Fecha:** 30 de noviembre de 2026  
**Versión:** 1.0 (propuesta para validar con el profesor)  
**Repositorio previsto:** `tam-billetes-agente` (monorepo: datos, entrenamiento, inferencia, agente, app)

> **Nota de implementación (4 de diciembre de 2026):** el repositorio incluye el detector entrenado YOLO26n v2, copiado desde el proyecto de Optimización, con pesos PyTorch y ONNX. El modelo se entrenó con `billetes_det_v2`: 14.963 imágenes y 15.452 instancias obtenidas al fusionar v1 con 702 imágenes de la exportación Roboflow `billetes-7i64h` v8. Esta exportación de 936 imágenes es una fuente adicional, no el dataset completo del modelo. Las referencias del plan a YOLOv8n corresponden a la propuesta inicial; la ficha del artefacto incluido está en [`models/model_card.md`](../models/model_card.md) y los datos en [`data/README.md`](../data/README.md). La descarga local de Mendeley está incompleta y no participa en el modelo.

---

## 0. Resumen ejecutivo

Este proyecto no es "una app que dice cuánto vale un billete". Es un sistema de **percepción financiera aumentada** para personas ciegas o con baja visión: la persona muestra dinero a la cámara, el sistema cuenta y clasifica los billetes, y un agente conversacional le ayuda a entender cuánto tiene, cuánto le devolvieron o si le alcanza para algo. La diferencia con lo que ya existe (Cash Reader, CopReader, Seeing AI) es que aquí el problema central es **contar varios billetes en una mano, con oclusión, distancia y ángulos variables, y comunicar el resultado con un nivel de confianza honesto**.

La hipótesis principal es que el fallo actual "solo funciona de cerca" es, sobre todo, un problema de **escala y resolución**, no de capacidad del modelo. Un billete de 153 mm a 3 m ocupa unos 77 px en un frame de 1920 px; si además el detector recibe la imagen redimensionada a 640 px, el billete queda en ~26 px. Es muy difícil que un YOLO clasifique bien la textura de un billete en 26 px. El plan propone demostrar esto con un experimento controlado antes de gastar tiempo en modelos más grandes:

1. **Medir** el fallo actual por distancia, ángulo, luz y oclusión con un set de prueba estratificado.
2. **Ablar** resolución de entrada (640 vs 1280), datos multi-escala y capacidad (n vs s). Si con 1280 + datos multi-escala se recupera la mayor parte del rendimiento, no se necesita un modelo más "inteligente"; si no, se escala a YOLOv8s/YOLO11s o a un pipeline de dos etapas.
3. **Contar** con detector + seguimiento temporal + votación, y usar **percepción activa** (el agente le pide al usuario separar o mover los billetes) para los casos de oclusión severa.
4. **Agente** con herramientas deterministas: el LLM nunca calcula dinero; solo interpreta lenguaje y llama funciones. La aritmética y el conteo viven en código verificable.
5. **Evaluar** con usuarios ciegos o con baja visión, no solo con métricas de mAP.

**Rango operativo recomendado:** 0.3–1.5 m (el teléfono en la mano, apuntando a la otra mano o a una mesa). 2–3 m como objetivo extendido. No prometer 5 m: a esa distancia los píxeles no alcanzan para distinguir denominaciones finas.

**Alcance del MVP:** billetes colombianos de la familia actual (2.000, 5.000, 10.000, 20.000, 50.000 y 100.000; el de 1.000 como extensión), conteo de billetes separados o abanicados, total por voz y agente con preguntas de contabilidad básica. **Fuera de alcance:** detección de falsificaciones, monedas (extensión), asesoría financiera, y cualquier promesa de autenticidad.

**Orden de construcción:** primero el conteo (percepción + estado estructurado), después el agente. El agente no tiene sentido si el estado que recibe no es confiable. La capa de lenguaje se construye sobre números que ya funcionan, no al revés.

### Primeros 7 días (checklist)

- [ ] Auditar el dataset actual: distribución de tamaños de billete, distancias, duplicados por frames y posible fuga entre train/val/test.
- [ ] Reproducir el baseline y evaluarlo en 50–100 imágenes propias a 0.3, 1.0 y 2.0 m.
- [ ] Definir el probe set (6 denominaciones × 6 distancias × 3 ángulos × 3 luces; ~1.200 imágenes).
- [ ] Descargar 2–3 datasets públicos y verificar licencias (Mendeley, Roboflow; solicitar CopReader a los autores).
- [ ] Escribir el protocolo de captura y el consentimiento informado (si se graban personas).
- [ ] Reservar GPU y crear el repo con la estructura `data/ training/ inference/ agent/ app/ reports/`.

---

## 1. La tesis: qué problema estamos resolviendo realmente

Hay tres formas de plantear el proyecto y solo una es defendible como proyecto de TAM:

**Planteamiento débil:** "entrenar un YOLO para reconocer billetes colombianos". Ya está hecho (CopReader, Cash Reader, Roboflow). Es un ejercicio de ingeniería, no una pregunta de aprendizaje de máquina.

**Planteamiento intermedio:** "mejorar un YOLO para que detecte billetes a distancia". Es mejor, pero sigue siendo una receta: más datos, más resolución, listo.

**Planteamiento fuerte:** "¿qué tan lejos se puede llevar la percepción de billetes cuando el usuario no puede ver y el costo de un error es dinero real?" Eso obliga a estudiar **cambio de distribución** (escala, ángulo, luz, oclusión), **calibración y abstención** (es mejor decir "no estoy seguro" que dar un total equivocado), **conteo de instancias** (no es detección, es contar objetos que se solapan), y **agentes con herramientas** (el lenguaje no debe alucinar aritmética). Eso sí es TAM.

La tesis filosófica que ordena todo el diseño es esta:

> Para una persona ciega, un sistema que dice "105.000 pesos" con seguridad cuando en realidad hay 85.000 es peor que un sistema que dice "no puedo contar bien, separá los billetes". El valor no está en la exactitud promedio, sino en la **exactitud condicionada a la confianza**. Un error silencioso es una pérdida económica y de autonomía; una abstención honesta es una invitación a colaborar.

De ahí se derivan cuatro principios de diseño:

1. **El dinero lo calcula el código, no el modelo de lenguaje.** El LLM interpreta la pregunta y redacta la respuesta; los números salen de funciones deterministas y auditables.
2. **La percepción debe saber cuándo no sabe.** Confianza calibrada, estabilidad temporal y abstención antes de reportar un total.
3. **La interacción puede simplificar la percepción.** Si el montón está muy solapado, el agente pide separar, rotar o mostrar de a uno. Es más robusto que forzar a la visión a resolver una oclusión imposible.
4. **Privacidad por defecto.** La cámara ve dinero y entorno; el procesamiento de percepción debe ser local. La nube es opcional y explícita, nunca el camino por defecto.

---

## 2. Contexto: Colombia, efectivo y discapacidad visual

Una aclaración de términos: el paraguas es **personas con discapacidad visual**; **baja visión** es una condición específica (visión funcional reducida, no ceguera total), y **ceguera** es la pérdida total o casi total. En este documento uso "personas ciegas o con baja visión" para nombrar a las usuarias previstas, sin reducir la diversidad de la población.

- Según el censo DANE 2018, **7,1 % de la población colombiana tiene discapacidad visual** (dato citado por Bolaños-Fernández y Bacca-Cortes, 2024). Es una población grande y heterogénea: incluye baja visión, ceguera total y personas mayores con pérdida progresiva.
- El efectivo sigue siendo central en la vida cotidiana: pagos en tiendas, transporte, mercado, propinas, cambio. Aunque Bre-B y los pagos digitales crecen, la persona ciega sigue recibiendo y entregando billetes.
- El Banco de la República incorporó **marca táctil en braille desde 2010** y **marcas táctiles en alto relieve desde 2016**, además de diferencias de tamaño por denominación en la nueva familia. El problema: el uso y el desgaste borran el relieve; y no todas las personas leen braille. La tecnología es un complemento, no un reemplazo.
- La nueva familia tiene tamaños distintos: 2.000 (128×66 mm), 5.000 (133×66), 10.000 (138×66), 20.000 (143×66), 50.000 (148×66) y 100.000 (153×66). Esa diferencia de tamaño es una señal útil, pero a distancia se pierde.
- Ya existen soluciones: **Cash Reader** (114 monedas, offline, un billete a la vez, vibración), **CopReader** (Colombia, MobileNetV2, 96 % en campo, offline, un billete/moneda a la vez), **Seeing AI**, **Envision**, **OrCam**. Ninguna resuelve el conteo de varios billetes en una mano con diálogo financiero.

**El vacío:** no hay un sistema colombiano que (a) cuente varios billetes, (b) sea robusto a distancia/ángulo/oclusión, (c) comunique confianza y se abstenga, y (d) converse con el usuario sobre el dinero. Ahí está la contribución.

---

## 3. Diagnóstico del modelo actual: por qué "solo funciona cerca"

No tengo tu modelo ni tu dataset, así que el plan no asume una causa; la mide. Asumo que "YOLO B8N" es **YOLOv8n**; si es otro, el protocolo aplica igual. La hipótesis más probable se puede explicar con números.

### 3.1 Presupuesto de píxeles

Supongamos una cámara de teléfono con 1920×1080 efectivos y un campo de visión horizontal (HFOV) de ~65°. El ancho visible a distancia `d` es:

`W(d) = 2·d·tan(65°/2) ≈ 1.27·d`

La cantidad de píxeles por metro es `1920 / W(d)`, y un billete de 153 mm ocupa aproximadamente:

`px_billete(d) ≈ (0.153 × 1920) / (1.27·d) ≈ 231 / d`

| Distancia | Píxeles del billete en 1920 px | Tras redimensionar a 640 | Tras redimensionar a 1280 |
|---:|---:|---:|---:|
| 0.3 m | 770 | 257 | 513 |
| 0.5 m | 462 | 154 | 308 |
| 1.0 m | 231 | 77 | 154 |
| 1.5 m | 154 | 51 | 103 |
| 2.0 m | 116 | 39 | 77 |
| 3.0 m | 77 | 26 | 51 |
| 5.0 m | 46 | 15 | 31 |

Lectura: a 3 m el billete de 100.000 existe en la imagen (77 px), pero si el detector recibe 640 px se queda con 26 px; el de 2.000 (128 mm) ocupa aún menos, ~64 px en 1920 y ~21 px en 640. Ahí no hay textura, retrato ni número legible; solo un rectángulo de color. **Los píxeles existen en la captura; el resize los tira.** Con una cámara de 12 MP el billete tiene más píxeles en el frame original (a 3 m, ~160 px), pero el resize a 640 los reduce a ~25 px; por eso SAHI (tiles) o recortar la región de interés suele rendir más que cambiar de arquitectura.

### 3.2 Hipótesis de causas (en orden de probabilidad)

1. **Sesgo de escala del dataset.** Si todas las fotos son close-ups donde el billete llena el frame, el modelo aprende un prior "billete = objeto grande". Con mosaic y scale augmentation se mitiga poco: si todos los objetos son grandes, el mosaic sigue produciendo objetos grandes. A 3 m el objeto es 10–20 veces más pequeño que en entrenamiento.
2. **Resolución de inferencia.** Entrenar a 640 y desplegar a 640 es cómodo, pero un billete lejano cae por debajo del tamaño mínimo útil del P3 (stride 8). A 1280 se duplica el presupuesto de píxeles, a costa de latencia.
3. **Falta de ejemplos parciales/ocluidos.** En una mano abanicada cada billete se ve como una franja; si el dataset solo tiene billetes completos, el detector no aprende a detectar la parte visible.
4. **Confusión fina entre denominaciones.** 10.000 vs 20.000 vs 50.000 comparten paleta y estructura; a baja resolución la textura desaparece. Esto no se arregla solo con más datos de detección; puede requerir un clasificador dedicado sobre el recorte.
5. **Capacidad del modelo.** YOLOv8n tiene ~3,2 M de parámetros. Es capaz de mucho, pero la clasificación fina a baja resolución es justo donde la capacidad importa. Es la última hipótesis, no la primera.
6. **Fuga de datos en la validación.** Si el dataset se partió por frames de video y no por escena/sesión, la validación está inflada y el fallo real es mayor. Revisar esto antes de concluir anything.

### 3.3 Experimento de diagnóstico (semana 1–2)

**Objetivo:** producir una curva de rendimiento vs distancia/ángulo/oclusión, no una anécdota.

- Construir un **probe set** estratificado, congelado, que no se use para entrenar:
  - 6 denominaciones (2k, 5k, 10k, 20k, 50k, 100k) × 6 distancias (0.3, 0.5, 1.0, 1.5, 2.0, 3.0 m) × 3 ángulos (0°, 30°, 60°) × 3 luces (interior, exterior, baja) × 3 contextos (solo, en mano abanicado, parcial/ocluido).
  - Diseño factorial fraccionado: ~1.200–1.500 imágenes, no 972 celdas completas. Cada celda con 1–2 ejemplos; el resto se cubre con el set de entrenamiento.
  - Fondo variados, manos de distintas personas, billetes nuevos y usados, ambas caras.
- Evaluar el modelo actual en cuatro configuraciones: 640 vs 1280, con y sin SAHI. Reportar mAP50, mAP50-95, AP por clase, matriz de confusión y error de conteo/valor por bucket.
- Repetir con el modelo reentrenado solo con close-ups a 1280: si mejora poco, el problema no es solo resolución; si mejora mucho, es resolución + escala.
- **Criterio de decisión:** si la caída de mAP de 0.5 m a 3 m es > 40 puntos y 1280 + SAHI recupera > 20 puntos, la prioridad es datos/resolución. Si no, pasar a capacidad (s) y a dos etapas.

**Entregable:** `reports/01_diagnostico.md` con curvas, tablas y una frase clara: "el cuello de botella es X".

---

## 4. Estado del arte

### 4.1 Reconocimiento de billetes

- **Enfoques clásicos:** SURF/SIFT + verificación geométrica (RANSAC), reconocimiento por componentes, análisis de color/textura. Funcionan con imagen de referencia y buena iluminación, pero sufren con oclusión, arrugas y cambios de escala. La literatura de "banknote recognition for the blind" ya señalaba la necesidad de guiar al usuario y tolerar oclusión (component-based recognition, PMC3363999).
- **Deep learning:** YOLOv5 + MobileNetV2 en **CopReader** (Universidad del Valle, 2024). Dataset de 8.640 imágenes (720 por clase; 11 clases de moneda + clase "sin moneda"), aumentación de brillo, rotación, desenfoque y flip. MobileNetV2 obtuvo ~99 % de exactitud de clasificación y 96 % en pruebas de campo con 10 personas ciegas y 10 videntes; la versión con video mejoró a precision 0.96 / recall 0.97. Limitaciones: un billete/moneda a la vez, sin conteo múltiple, sin agente conversacional, sin análisis de distancia.
- **Dataset Mendeley "Original and counterfeit Colombian peso banknotes"** (Pachón-Suescún, Ballesteros, Renza, 2021): 7.280 imágenes por conjunto (ds1–ds3), 13 clases (6 originales, 6 falsas, fondo), rotación, vistas parciales y variación de iluminación. Licencia CC BY 4.0. Útil para preentrenamiento y robustez; no está pensado para escenas multi-billete ni para las 7 denominaciones actuales.
- **Roboflow "Colombian Bills Detection"**: 2.878 imágenes, 6 clases (2k–100k, sin 1k), mAP50 88,1 %, precision 86,7 %, recall 80,5 %, CC BY 4.0. Buen baseline, pero las muestras visibles son close-ups.
- **Cash Reader:** 114 monedas, offline, un billete a la vez, vibración por denominación, SDK. Reporta más de 1 millón de descargas. Es el referente comercial de UX; no resuelve conteo ni diálogo.
- **Brecha:** no hay dataset público colombiano estratificado por distancia/ángulo/oclusión, ni un sistema que cuente varios billetes y converse.

### 4.2 Detección de objetos pequeños y cambio de escala

- **SAHI (Slicing Aided Hyper Inference):** divide la imagen en tiles solapados, corre el detector en cada tile a escala nativa y fusiona con NMS. Es la palanca más directa cuando la resolución está en el frame pero se pierde en el resize. Costo: más latencia; requiere presupuesto.
- **Entrenamiento multi-escala:** mosaic, scale jitter agresivo, copy-paste de billetes a escalas pequeñas, imágenes de alta resolución con objetos pequeños. No basta con `scale=0.5` si el dominio objetivo es 10× más pequeño.
- **Cabezas P2 / high-resolution features:** pueden ayudar, pero Ultralytics no las expone trivialmente; es una modificación de arquitectura, no un flag. Reservarlo como experimento, no como baseline.
- **OBB (Oriented Bounding Box):** YOLO11n-obb / YOLOv8n-obb detectan cajas rotadas; útil para billetes inclinados y abanicados. Costo: otro formato de anotación y menor ecosistema.
- **Destilación:** entrenar un teacher grande (s/m) y destilar a n para despliegue. Útil si la capacidad resulta ser el cuello de botella.
- **Modelos:** YOLO11n (2,6 M params, 39,5 mAP COCO a 640), YOLO11s (9,4 M, 47,0), YOLOv8n (~3,2 M, ~37,3), YOLOv8s (~11,2 M, ~44,9). RT-DETR como referencia de precisión, no de latencia móvil. Los números COCO no predicen el dominio; solo orientan.

**Conclusión técnica:** primero exprimir resolución y datos; después capacidad. Un modelo más grande con el mismo dataset close-up seguirá fallando a distancia.

### 4.3 Conteo de instancias y oclusión

- **Detección + NMS** cuenta instancias separadas; falla cuando dos billetes se solapan y el NMS fusiona o elimina cajas.
- **Seguimiento temporal (ByteTrack/BoT-SORT):** asigna IDs a detecciones entre frames; permite contar únicos y estabilizar la denominación por votación. Es la forma más práctica de contar en video sin reentrenar.
- **Segmentación de instancias (YOLO11-seg):** puede separar billetes solapados, pero necesita máscaras y más anotación; no es el primer paso.
- **OBB:** modela mejor la geometría de un billete inclinado; ayuda al recorte y a la rectificación.
- **Oclusión:** entrenar con ejemplos parciales y etiquetar solo la parte visible; usar "occlusion-aware training". Para montones muy apilados, la solución robusta es **percepción activa**: pedirle al usuario que separe o que muestre de a uno.
- **Conteo guiado:** en vez de exigir que un solo frame resuelva un montón, el agente puede decir "mostrame el primer billete", contar, "ahora el siguiente", y acumular. Es más lento, pero convierte un problema de visión imposible en una secuencia de problemas fáciles. Para una persona ciega, la previsibilidad y la confirmación valen más que la velocidad.
- **Modelos de conteo abierto:** CountGD, T-Rex2 y similares permiten contar con prompts de texto, pero son pesados, no están especializados en denominaciones y no resuelven la aritmética; se pueden usar como referencia o para experimentos, no como MVP.

### 4.4 Asistentes para personas ciegas

- **Be My AI (Be My Eyes + GPT-4V, 2023):** descripción conversacional de imágenes, preguntas de seguimiento, más de 1 millón de usuarios. Es el estado del arte en "preguntale a la IA sobre una foto"; no está especializado en contar dinero ni en aritmética financiera.
- **Seeing AI (Microsoft):** canales de moneda, texto, personas, escenas; fuerte en OCR y objetos; no cuenta montones.
- **Envision / OrCam:** gafas y dispositivos; descripción, lectura, moneda; costo alto.
- **VISTA (2026):** benchmark de percepción egocéntrica y asistencia para personas ciegas o con baja visión; evidencia que los benchmarks generales no bastan para tareas cotidianas. Útil para enmarcar la evaluación.
- **Hallazgos de HCI:** las personas usuarias quieren respuestas cortas, control de verbosidad, repetición, confirmación y privacidad; la latencia y la confianza importan tanto como la exactitud. La interfaz debe funcionar con TalkBack/VoiceOver, auriculares y vibración.

### 4.5 Productos y benchmarks

| Sistema | Qué hace | Limitación para este proyecto |
|---|---|---|
| Cash Reader | Identifica un billete, offline, vibración | No cuenta varios ni conversa |
| CopReader | Billetes/monedas colombianas, offline, un objeto | No cuenta montones ni conversa |
| Seeing AI | Escenas, texto, moneda | No especializado en conteo de efectivo |
| Be My AI | Descripción conversacional | No es aritmética financiera confiable |
| Envision/OrCam | Asistencia visual general | Costo, no conteo específico |

### 4.6 Contribución defendible

1. **Dataset colombiano estratificado** por distancia, ángulo, luz y oclusión, con protocolo reproducible y particiones por escena (no por frame).
2. **Estudio controlado de cambio de escala** en detección de billetes: resolución vs datos vs capacidad. Responde una pregunta de TAM con evidencia, no con intuición.
3. **Pipeline de conteo** detector + tracker + votación + abstención, con percepción activa para oclusión.
4. **Agente financiero con herramientas deterministas** y evaluación contra una línea base de reglas y contra un VLM directo. El resultado esperado: el VLM describe, pero no cuenta; el pipeline especializado cuenta, pero no conversa; el híbrido hace ambas.
5. **Estudio de usuario** con personas ciegas o con baja visión (piloto y final), con métricas de éxito de tarea, tiempo, confianza y carga cognitiva.

---

## 5. Datos

### 5.1 Datasets existentes (punto de partida)

| Dataset | Tamaño | Clases | Condiciones | Licencia | Uso recomendado |
|---|---:|---|---|---|---|
| CopReader (paper, 2024) | 8.640 imágenes | 11 monedas + "sin moneda" | close-ups, arrugas, suciedad, oclusión, desenfoque | No público (solicitar a autores) | Referencia y preentrenamiento si se obtiene |
| Mendeley "Original and counterfeit COP" | 7.280 por conjunto (ds1–ds3) | 6 originales + 6 falsas + fondo | rotación, vistas parciales, iluminación | CC BY 4.0 | Preentrenamiento/robustez; filtrar falsas y adaptar clases |
| Roboflow "Colombian Bills Detection" | 2.878 | 2k, 5k, 10k, 20k, 50k, 100k | close-ups, fondos variados | CC BY 4.0 | Baseline y preentrenamiento |
| Kaggle "World Paper Money" | ~87.5k archivos | 320 países | escaneos, no escenas | Ver licencia | Texturas para datos sintéticos, no entrenamiento directo |
| Imágenes oficiales BanRep | — | 6+ denominaciones | referencia | Uso editorial; verificar | Evaluación visual y diseño, no entrenamiento masivo |

**Advertencia:** el dataset de Mendeley tiene 6 denominaciones (probablemente sin el billete de 100.000, lanzado en 2020) y clases de falsificación que no necesitamos. No es el dataset final; es un buen preentrenamiento y una fuente de ejemplos difíciles.

### 5.2 Dataset propio: `CBW-CO` (Colombian Banknotes in the Wild)

**Objetivo:** 6.000–10.000 imágenes reales, balanceadas por denominación y condición, más 20.000–30.000 sintéticas. No hace falta un factorial completo; sí que cada bucket tenga suficientes ejemplos para una curva de error con intervalos de confianza.

Dimensiones a cubrir:

- **Denominación:** 2k, 5k, 10k, 20k, 50k, 100k (MVP); 1k como extensión.
- **Cara:** anverso y reverso (el reverso es más difícil; no descartarlo).
- **Distancia:** 0.3, 0.5, 1.0, 1.5, 2.0, 3.0 m (medida con cinta; registrar el valor).
- **Ángulo:** 0°, 30°, 60°; rotación en el plano y fuera del plano.
- **Luz:** interior fluorescente, exterior sol, contraluz, baja luz, flash.
- **Contexto:** mesa, mano abanicada (3–5 billetes), mano en abanico cerrado, billete parcialmente cubierto, billete arrugado, billetera, bolsillo, mostrador.
- **Fondo:** madera, tela, mármol, cemento, césped, escritorio, mano, otras monedas/objetos.
- **Negativos:** manos vacías, otras monedas, recibos, tickets, billetes de otros países, papeles del mismo tamaño, tarjetas.
- **Personas:** al menos 3 tonos de piel y 2 tamaños de mano; manos con y sin accesorios.
- **Condición:** billetes nuevos, usados, arrugados, con marcas; no romper billetes (usar réplicas impresas para los casos extremos, marcadas como sintéticas).

**Protocolo de captura (resumen):**

1. Fijar un teléfono con trípode o pedir a un asistente que sostenga la cámara; medir distancia con cinta.
2. Capturar ráfagas de video además de fotos: el video da movimiento, blur y variación natural; extraer frames con un criterio (no todos).
3. Registrar metadata por imagen: denominación, cara, distancia, ángulo, luz, contexto, escena, dispositivo, persona.
4. Anotar cajas con CVAT o Roboflow; para billetes parciales, etiquetar la **parte visible** y marcar `occluded=true`.
5. Dos anotadores en el 10 % de las imágenes; calcular acuerdo (Cohen's kappa) y adjudicar discrepancias.
6. Guardar un **split por escena/sesión**, no por frame. El test set se congela al final de la semana 4 y no se toca hasta la evaluación final.

**Tamaño realista:** 1.200 imágenes para el probe set (diagnóstico), 5.000–6.000 para entrenamiento/validación, 1.000 para test. Con captura scripted y un asistente, es factible en 3–4 semanas; la anotación es el cuello de botella, así que usar auto-etiquetado con el modelo actual y corregir.

### 5.3 Datos sintéticos

Pipeline con OpenCV + Albumentations:

1. Recorte de alta resolución de cada billete (propio, no descargado) → homografía aleatoria (perspectiva, rotación, escala).
2. Composición sobre fondos aleatorios (texturas, mesas, manos) con sombras y oclusión.
3. Variaciones fotométricas: temperatura de color, exposición, brillo, contraste, reflexión especular, sombra dura.
4. Degradaciones: motion blur, defocus, ruido, JPEG, reescalado.
5. Copy-paste de instancias (Simple Copy-Paste) para escenas multi-billete.
6. Validación sim-to-real: entrenar con sintético y evaluar en el test real; si la brecha es grande, reducir la proporción de sintético o mejorar la aleatorización.

**Regla:** el sintético no debe superar el 50 % del dataset de entrenamiento en la primera iteración. Su valor es cubrir escalas/ángulos raros, no reemplazar la realidad.

### 5.4 Particiones, fuga de datos y reproducibilidad

- Split por **escena** (fondo + sesión + persona), no por frame. Si hay video, todos los frames de una escena van al mismo split.
- Test set independiente: otro teléfono, otra ciudad, otras manos, otro día.
- Un **OOD test** con un dispositivo distinto y condiciones no vistas (por ejemplo, cámara de un portátil) para medir generalización.
- Versionar datasets con DVC o Git LFS; guardar hashes y el script de creación.
- Semillas fijas; registrar configuración en YAML; logs en W&B o MLflow.

### 5.5 Ética y privacidad

- Aprobación del comité de ética de la universidad antes de grabar con personas.
- Consentimiento informado; derecho a retirarse; compensación por tiempo.
- No grabar rostros ni datos personales; difuminar números de serie si aparecen.
- Almacenamiento cifrado; acceso restringido; no subir imágenes a servicios cloud sin consentimiento explícito.
- Para la recolección de datos, usar personas videntes del equipo; para las pruebas de usuario, personas ciegas o con baja visión, con acompañamiento.
- Ley 1581 de 2012 (protección de datos personales) y lineamientos de la universidad.

---

## 6. Modelado

### 6.1 Línea base y candidatos

| ID | Modelo | Entrada | Rol | Hipótesis |
|---|---|---|---:|---|
| A | YOLOv8n actual | 640 | Baseline | Punto de partida |
| B | YOLOv8n | 1280 | Resolución | Recupera parte del rendimiento |
| C | YOLOv8n | 1280 + datos multi-escala | Datos | La mayor parte del gap es datos |
| D | YOLOv8s | 1280 + datos C | Capacidad | Si D >> C, la capacidad importa |
| E | YOLO11n | 1280 + datos C | Arquitectura | Mejor eficiencia/precisión |
| F | Dos etapas: detector + clasificador | 1280 / crop | Fine-grained | Mejor en denominaciones confundibles |
| G | YOLO11n-obb | 1024/1280 | Ángulos | Mejor geometría de billetes inclinados |
| H | C + tracking | video | Conteo | Estabiliza y reduce errores |

No entrenar todos a la vez. Orden: A → B → C → (D/E) → F → G → H. Cada experimento responde una pregunta y se detiene si no aporta.

Nota: si el entorno ya tiene YOLO26 (NMS-free, orientado a edge), incluirlo como candidato de eficiencia, no como baseline; el estudio de escala se hace igual con YOLOv8n/YOLO11n.

### 6.2 Receta de entrenamiento

- Pesos preentrenados COCO; `imgsz=1280` para B–H; `epochs=100–200` con early stopping; batch según GPU.
- Optimizador SGD o AdamW; cosine schedule; warmup; weight decay.
- Mosaic 1.0 → 0.0 en las últimas 10 epochs; scale 0.5–0.9; degrees ±10–30; perspective; translate; HSV; blur; copy-paste.
- **Aumentación específica de escala:** pegar billetes pequeños en fondos grandes; entrenar con imágenes de 1280 donde el billete ocupe 20–200 px, no solo 400–1000 px.
- **Aumentación de iluminación:** temperatura de color, exposición, sombras, flash; simular luz mixta.
- **Negativos duros:** manos vacías, recibos, otras monedas, billetes de otros países.
- Balance de clases: no sobremuestrear 100k (es la más fácil); vigilar 10k/20k/50k.
- Reproducibilidad: 3 semillas para las comparaciones principales; media ± desviación; intervalos bootstrap.

### 6.3 Dos etapas: detector + clasificador

La idea: separar "¿dónde hay un billete?" de "¿qué denominación es?". El detector puede ser **class-agnostic** (billete vs fondo), lo que reduce la carga de clases y mejora la localización a distancia. Luego, cada caja se recorta, se rectifica con homografía (si hay 4 esquinas) y se clasifica con una red de clasificación (MobileNetV3, EfficientNet-B0, ConvNeXt-T) entrenada con recortes de alta resolución y aumentados a baja resolución.

Ventajas:
- El detector no necesita resolver textura fina; solo localizar.
- El clasificador ve el recorte a resolución completa, no el frame entero downsampled.
- Se puede entrenar el clasificador con datasets de clasificación existentes (Mendeley, CopReader) y con recortes propios.
- Permite "rechazo" si la confianza es baja, sin afectar la detección.

Desventajas:
- Dos modelos, más latencia y complejidad.
- Errores de localización se propagan.
- La rectificación requiere esquinas; si el billete está muy ocluido, no hay homografía.

**Criterio:** si el detector de 7 clases (C/D) confunde 10k/20k/50k en el test por distancia, probar F. Si F no mejora, el problema es de píxeles, no de arquitectura.

### 6.4 OBB y oclusión

- OBB si los billetes aparecen muy rotados o abanicados; el formato de anotación es más costoso.
- Para oclusión, entrenar con `occluded` y pérdida que no penalice la parte no visible; o etiquetar solo la región visible.
- Para montones, no insistir en un solo frame: usar video y percepción activa.

### 6.5 Destilación y cuantización

- Si D/E mejora mucho, destilar el teacher a n para el despliegue; medir la caída.
- Exportar a ONNX → TFLite/LiteRT o NCNN; cuantización INT8; medir mAP y latencia en el dispositivo.
- Presupuesto: 15–30 FPS en un teléfono de gama media para el detector; si no, bajar resolución o usar detección cada N frames + tracking.

### 6.6 Experimentos y ablaciones (tabla de verdad)

| Pregunta | Comparación | Métrica decisiva |
|---|---|---|
| ¿Resolución? | A vs B | mAP@3m, px del billete |
| ¿Datos multi-escala? | B vs C | mAP@3m, brecha close/far |
| ¿Capacidad? | C vs D/E | mAP@3m, params/latencia |
| ¿Dos etapas? | C vs F | AP 10k/20k/50k, amount error |
| ¿OBB? | C vs G | mAP en 30°/60° |
| ¿Tracking? | C vs H | exact-match de conteo |
| ¿Sintético? | C con/sin | brecha sim-to-real |
| ¿Cuantización? | C FP32 vs INT8 | caída de mAP, FPS |

**Regla de oro:** ninguna comparación se reporta con una sola semilla ni con un solo número global. Siempre por bucket de distancia y por clase.

---

## 7. Conteo en tiempo real

### 7.1 Pipeline

```
frame → ROI/manos → detector (YOLO) → NMS/Soft-NMS → tracker (ByteTrack)
      → votación de denominación por track → conteo estable → total
      → confianza/abstención → agente → voz/háptica
```

- **ROI:** recortar la región de la mano/mesa antes de detectar; recupera píxeles sin SAHI completo.
- **Detección:** confianza baja (0.25–0.35) para no perder billetes parciales; NMS moderado; Soft-NMS si hay solapamiento.
- **Tracking:** ByteTrack o BoT-SORT; un track = un billete; si un track se pierde, no contar dos veces.
- **Votación:** para cada track, acumular denominaciones de varios frames; reportar la moda con confianza.
- **Estabilización:** exigir k de n frames con el mismo conteo; histéresis; si no se estabiliza, abstenerse.

### 7.2 Estrategias para billetes superpuestos

1. **Billetes separados:** un frame basta.
2. **Abanico:** video + tracking; el movimiento relativo separa las instancias.
3. **Montón cerrado:** percepción activa. El agente pide "separá los billetes" o "mostrame uno por uno"; el conteo se acumula por turnos.
4. **Billete parcial:** detectar la parte visible; si la confianza es baja, pedir que lo gire.
5. **Billete arrugado:** el detector puede fallar; pedir que lo estire; si no, abstenerse.

**Resultado esperado:** no prometer conteo perfecto de un montón cerrado. Prometer conteo confiable de billetes separados/abanicados y un modo guiado para montones. Esa honestidad es parte del diseño.

### 7.3 Incertidumbre y abstención

- **Calibración:** temperature scaling o isotonic regression sobre el set de validación; medir ECE y reliability diagram.
- **Selective prediction:** elegir un umbral de confianza para reportar; calcular la curva riesgo-cobertura. El objetivo no es 100 % de cobertura, sino que los errores graves sean raros y detectables.
- **Reglas de abstención:**
  - Conteo inestable entre frames.
  - Confianza media < umbral.
  - Denominación con margen pequeño entre las dos clases más probables.
  - Billete con área visible < 30 %.
  - Total que cambia al mover la cámara sin que el usuario agregue/quitará billetes.
- **Mensajes:** "Veo tres billetes, pero no estoy seguro del de 20 mil. ¿Me lo acercás?" Es más útil que un total silenciosamente equivocado.

### 7.4 Métricas de conteo

- **Exact-match de conteo:** proporción de imágenes/videos donde el número de billetes es exacto.
- **MAE de conteo:** error absoluto medio.
- **Exact-match de valor:** proporción donde el total en COP es exacto.
- **MAE de valor:** error absoluto medio en pesos.
- **Tasa de abstención:** proporción de casos donde el sistema dice "no estoy seguro".
- **Tasa de error no detectado:** casos donde reporta un total seguro pero equivocado. Es la métrica más importante para la confianza.
- Desagregar por escenario (separado, abanico, montón), distancia y denominación.

---

## 8. Capa agéntica y voz

### 8.1 Principio: el LLM no calcula dinero

El agente recibe un estado estructurado, no una imagen cruda:

```json
{
  "scan_id": "2026-11-30T10:42:13-05:00",
  "bills": [
    {"denomination": 20000, "count": 2, "confidence": 0.94},
    {"denomination": 10000, "count": 2, "confidence": 0.91},
    {"denomination": 50000, "count": 1, "confidence": 0.88}
  ],
  "total": 110000,
  "stable": true,
  "warnings": []
}
```

El LLM puede decir "veo cinco billetes: dos de 20, dos de 10 y uno de 50; total 110 mil". Pero el total lo calcula `get_total()`, no el modelo. Si el LLM intenta hacer aritmética, se compara con el resultado de la herramienta y se corrige. Esto elimina la alucinación numérica, que es el riesgo más grave en una aplicación financiera.

### 8.2 Arquitectura

```
┌──────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│ Cámara       │────▶│ Percepción local    │────▶│ Estado estructurado│
│ Micrófono    │     │ YOLO + tracker +    │     │ JSON + ledger     │
│ Botón/táctil │     │ clasificador        │     └────────┬─────────┘
└──────────────┘     └─────────────────────┘              │
                                                          ▼
┌──────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│ TTS/háptica  │◀────│ Validador de salida │◀────│ Agente (LLM +    │
│ Pantalla     │     │ (números, estado)   │     │ herramientas)    │
└──────────────┘     └─────────────────────┘     └──────────────────┘
```

- **Percepción local:** corre en el teléfono/portátil; no depende de internet.
- **Agente:** puede ser local (Qwen2.5-3B/7B, Llama 3.2) o cloud (GPT-4o-mini, Gemini Flash). El modo offline usa un parser de intenciones + reglas; el modo online usa LLM para lenguaje natural.
- **Validador:** antes de hablar, verifica que los números de la respuesta coincidan con el estado; si no, regenera o usa una plantilla.
- **Ledger local:** SQLite cifrado; transacciones con confirmación del usuario.

### 8.3 Herramientas del agente

| Herramienta | Entrada | Salida | Uso |
|---|---|---|---|
| `scan` | modo (foto/video/guía) | estado del scan | Contar billetes |
| `get_last_scan` | — | estado | Repetir el último resultado |
| `get_total` | — | entero COP | Total determinista |
| `count_by_denomination` | — | lista | Desglose |
| `start_guided_scan` | — | instrucciones | Montón oclusivo |
| `add_cash` | monto, categoría | confirmación | Registrar ingreso |
| `spend` | monto, categoría | confirmación | Registrar gasto |
| `get_balance` | — | entero COP | Saldo del ledger |
| `get_history` | rango | lista | Historial |
| `can_afford` | precio | booleano + diferencia | "¿Me alcanza?" |
| `describe_scene` | — | texto | VLM opcional, solo si el usuario lo pide |
| `repeat` | — | audio | Repetir |
| `help` | — | texto | Ayuda |

**Guardrails:**
- No afirmar autenticidad ("este billete es falso/verdadero"); solo denominación y conteo.
- No dar asesoría financiera; solo aritmética y registro.
- No registrar una transacción sin confirmación explícita.
- No enviar imágenes a la nube sin consentimiento; el modo por defecto es local.
- Si el estado está inestable, no reportar total; pedir re-scan.

### 8.4 Diálogo y UX para personas ciegas

**Ejemplos de diálogo (español colombiano):**

- Usuario: "¿Cuánto tengo acá?"  
  Agente: "Veo cinco billetes: dos de 20 mil, dos de 10 mil y uno de 50 mil. Total: 110 mil pesos. ¿Querés que los revise otra vez?"
- Usuario: "¿Me alcanza para 85 mil?"  
  Agente: "Sí. Tienes 110 mil; te sobran 25 mil."
- Usuario: "¿Qué billetes son?"  
  Agente: "Dos de 20, dos de 10 y uno de 50."
- Usuario: "No veo bien."  
  Agente: "Acercá la cámara un poco y separá los billetes. Cuando estén listos, decime 'listo'."
- Usuario: "¿Cuánto gasté hoy?"  
  Agente: "Hoy registraste 32 mil pesos en dos gastos: 20 mil en mercado y 12 mil en transporte."

**Principios de interacción:**

- **Audio primero, pantalla después.** La pantalla existe para baja visión, no para el flujo principal.
- **Respuestas cortas por defecto; detalle bajo demanda.** "110 mil" primero; "dos de 20, dos de 10 y uno de 50" si se pide.
- **Confirmación y repetición.** "¿Querés que lo repita?" y un gesto/botón para repetir.
- **Barge-in.** El usuario puede interrumpir; el agente se calla y escucha.
- **Vibración por denominación.** Patrones distintos para 10k, 20k, 50k; útil en público y con ruido.
- **Modo discreto.** No anunciar el monto en voz alta si hay gente; usar auricular/vibración.
- **Latencia.** Percepción < 200 ms/frame; respuesta hablada < 1.5 s para un scan; agente < 2.5 s. Si el LLM cloud tarda, decir "estoy contando" y luego responder.
- **Errores honestos.** "No estoy seguro" es una respuesta válida; nunca inventar un total.
- **Accesibilidad.** Compatible con TalkBack/VoiceOver; alto contraste; texto grande; navegación por gestos; no depender de la pantalla.
- **Idioma.** Español colombiano; números naturales ("ciento diez mil", no "110000"); reconocer "lucas", "mil", "pa'"; confirmar montos ambiguos.

### 8.5 Qué necesita realmente una persona ciega (ideas priorizadas)

1. **Saber cuánto tiene en la mano en segundos**, sin depender de otra persona.
2. **Desglose por denominación** para pagar exacto o dar cambio.
3. **Verificar el cambio recibido**; detectar si le devolvieron de menos.
4. **Verificar un retiro en cajero** o un pago en efectivo.
5. **Organizar la billetera**: separar por denominación, saber qué lleva.
6. **Presupuesto simple**: "¿cuánto gasté hoy?", "¿cuánto me queda para la semana?".
7. **Aritmética de la vida diaria**: "¿me alcanza?", "¿cuánto falta?", "¿cuánto es la mitad?".
8. **Confirmación y repetición** sin tener que rehacer todo.
9. **Modo discreto** para no anunciar cuánto dinero lleva.
10. **Funcionar sin internet** en tiendas, taxis y lugares con mala señal.
11. **Privacidad**: que la cámara no grabe ni suba imágenes.
12. **Confianza calibrada**: que el sistema distinga "estoy seguro" de "creo que".
13. **Guía activa**: que le diga cómo acomodar los billetes para que el sistema vea mejor.
14. **Aprender con el uso**: recordar sus denominaciones frecuentes y su forma de sostener el dinero.
15. **No reemplazar su criterio**: el sistema informa; la persona decide.

### 8.6 Stack de voz

- **STT:** Whisper (small/medium) con `faster-whisper` para CPU; Vosk para offline puro; Android SpeechRecognizer como fallback. Evaluar WER en español colombiano con ruido de tienda.
- **TTS:** Piper (offline, voces en español; verificar disponibilidad de voz colombiana), Coqui XTTS (más natural, más pesado), ElevenLabs (cloud, costo). Para el MVP, Piper offline; para la demo, la voz más natural posible.
- **Wake word / push-to-talk:** preferir push-to-talk o botón para privacidad y batería; wake word solo si se puede controlar falsos positivos.
- **Audio:** auriculares con cable/Bluetooth; ducking de música; volumen configurable; háptica complementaria.

### 8.7 Ablación: reglas vs LLM vs VLM

| Condición | Descripción | Qué mide |
|---|---|---|
| A | Menú de voz fijo + parser de intenciones | Línea base determinista, offline |
| B | LLM con herramientas (cloud o local) | Lenguaje natural, multi-turno |
| C | VLM directo ("¿cuántos billetes hay?") | ¿El modelo grande resuelve el conteo? |
| D | Pipeline especializado + LLM | Híbrido propuesto |

Hipótesis: C falla en conteo y denominación fina; B mejora la conversación pero no la percepción; D es el mejor equilibrio. Esta tabla es un resultado de TAM muy vendible: demuestra que "usar un modelo más grande" no es la solución mágica.

---

## 9. Arquitectura del sistema

```
┌──────────────────────────────────────────────────────────────────┐
│                         Aplicación (móvil/desktop)               │
│                                                                  │
│  ┌────────────┐   ┌──────────────┐   ┌────────────────────────┐  │
│  │ Captura    │──▶│ Percepción   │──▶│ Estado + ledger local  │  │
│  │ cámara/mic │   │ YOLO/tracker │   │ SQLite cifrado         │  │
│  └────────────┘   └──────────────┘   └───────────┬────────────┘  │
│                                                   │               │
│  ┌────────────┐   ┌──────────────┐   ┌───────────▼────────────┐  │
│  │ Salida     │◀──│ Validador    │◀──│ Agente (LLM + tools)   │  │
│  │ TTS/háptica│   │ de respuesta │   │ local o cloud          │  │
│  └────────────┘   └──────────────┘   └────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

**Modos:**
- **Scan rápido:** foto/video corto; responde total y desglose.
- **Scan en vivo:** video continuo; tracking; el usuario mueve los billetes.
- **Scan guiado:** el agente pide separar/mostrar de a uno; acumula.
- **Conversación:** preguntas sobre el último scan, ledger, presupuesto.
- **Offline:** percepción + parser de reglas + TTS local; el LLM cloud se desactiva.

**Latencia objetivo (gama media):**
- Detección: 15–30 FPS a 640 en el dispositivo; 5–15 FPS a 1280, compensado con tracking.
- Scan completo: < 2 s.
- Respuesta hablada: < 1.5 s (local) / < 3 s (cloud).
- Inicio de TTS: < 500 ms.

---

## 10. Evaluación

### 10.1 Percepción

- mAP50 y mAP50-95 global y por clase.
- AP por bucket de distancia (0.3–0.5, 0.5–1, 1–1.5, 1.5–2, 2–3 m), ángulo y luz.
- Matriz de confusión por denominación; recordar el par 10k/20k/50k.
- Tasa de falsos positivos en negativos (manos, recibos, otras monedas).
- Robustez a blur, oclusión, arrugas y cambios de iluminación.
- Comparación con el baseline actual y con el mejor modelo público (Roboflow) en el mismo test.

### 10.2 Conteo

- Exact-match de conteo y de valor; MAE.
- Por escenario: separado, abanico, montón, parcial.
- Tasa de error no detectado (reporta seguro pero está mal).
- Tasa de abstención y curva riesgo-cobertura.
- Latencia y FPS en el dispositivo.

### 10.3 Agente

- **Task success** en 20 escenarios guionados: pagar exacto, verificar cambio, contar un retiro, consultar saldo, registrar gasto, repetir, re-scan.
- **Tool-call accuracy:** ¿llamó la herramienta correcta con los argumentos correctos?
- **Hallucination rate:** denominaciones o montos que no están en el estado.
- **Unsafe answer rate:** total seguro pero equivocado; el más importante.
- **Latencia y costo** por turno.
- **WER** de STT en español colombiano con ruido; inteligibilidad de TTS.

### 10.4 Usuarios

- **Piloto (semana 12):** 5 personas ciegas o con baja visión; tareas guionadas; pensar en voz alta; iterar.
- **Estudio final (semana 13):** 10–15 participantes; diseño within-subject; contrabalancear orden de condiciones (A: app tipo CopReader de un billete; B: pipeline con voz fija; C: agente completo).
- **Métricas:** éxito de tarea, tiempo, errores, número de turnos, confianza (escala Likert), carga cognitiva (NASA-TLX adaptado), SUS adaptado, preferencia.
- **Cualitativo:** entrevistas semiestructuradas; analizar barreras, estrategias y confianza.
- **Ética:** consentimiento, aprobación del comité, derecho a retirarse, compensación.

### 10.5 Estadística

- 3 semillas para las comparaciones de modelos; media ± desviación.
- Intervalos de confianza bootstrap al 95 % para mAP y exact-match.
- McNemar para comparaciones pareadas de acierto/error.
- Tamaño del efecto (Cohen's d o diferencia de proporciones) además del p-valor.
- Pre-registrar las métricas principales antes de mirar el test final.

### 10.6 Análisis de errores

Taxonomía:
- **Percepción:** no detecta, detecta de más, caja mal localizada.
- **Clasificación:** confunde 10k/20k/50k, confunde cara, confunde billete con recibo.
- **Conteo:** doble conteo por tracking, pierde un billete, fusiona dos.
- **Agente:** intención mal interpretada, herramienta mal llamada, número alucinado, respuesta demasiado larga.
- **UX:** no sabe cómo sostener, no escucha, se frustra, no confía.

Para cada error: ejemplo, frecuencia, causa probable, mitigación, y si es aceptable o bloqueante.

---

## 11. Cronograma (16 semanas)

| Semana | Hito | Entregable | Criterio de aceptación |
|---:|---|---|---|
| 1 | Literatura, repo, reproducción del baseline | `reports/00_baseline.md` | El modelo actual corre y se evalúa |
| 2 | Probe set y diagnóstico | `reports/01_diagnostico.md` | Curva mAP vs distancia/ángulo |
| 3 | Protocolo de captura, primeras 2.000 imágenes | `data/cbw-co/v0` | 6 denominaciones, 4 distancias |
| 4 | Dataset v1 + anotación + split por escena | `data/cbw-co/v1` | Test congelado; kappa > 0.8 |
| 5 | Sintético + entrenamiento B/C | `runs/b_c_1280` | mAP@3m mejora vs baseline |
| 6 | Capacidad D/E + dos etapas F | `runs/d_e_f` | Decisión de arquitectura |
| 7 | Conteo + tracking + video | `reports/02_conteo.md` | Exact-match > 80 % en abanico |
| 8 | **Demo intermedia** | Video + reporte | Pipeline end-to-end funciona |
| 9 | Agente MVP: tools + voz | `app/agent` | 10 escenarios guionados |
| 10 | LLM/VLM + ablación | `reports/03_agente.md` | Tabla A/B/C/D |
| 11 | Empaquetado, offline, cuantización | `app/apk` o demo desktop | < 2 s por scan |
| 12 | Piloto con 5 usuarios | `reports/04_piloto.md` | Feedback y mejoras |
| 13 | Estudio final 10–15 usuarios | `reports/05_estudio.md` | Métricas y cualitativo |
| 14 | Ablaciones finales, estadística | `reports/06_final.md` | Tablas con IC 95 % |
| 15 | Escritura del informe/paper | `paper/main.pdf` | 8–10 páginas |
| 16 | Buffer, presentación, release | Demo + slides | Todo reproducible |

**Gates:**
- **G1 (semana 2):** si el diagnóstico no es concluyente, repetir con más imágenes; no avanzar a modelar sin curva.
- **G2 (semana 6):** si C no mejora, replantear el dataset; si D no mejora, cerrar la puerta a modelos grandes.
- **G3 (semana 8):** si el conteo no llega a 70 % exact-match, priorizar percepción activa y bajar la promesa de "montón".
- **G4 (semana 12):** si el piloto es negativo, simplificar el agente y reforzar la percepción.

---

## 12. Entregables

1. **Repositorio** con:
   - `data/` (scripts de captura, limpieza, splits, anotación),
   - `training/` (configs YAML, scripts, seeds),
   - `inference/` (ONNX/TFLite, pipeline de conteo),
   - `agent/` (tools, prompts, validador),
   - `app/` (prototipo),
   - `reports/` (diagnóstico, experimentos, estudio).
2. **Dataset `CBW-CO`** documentado (datasheet, licencia, protocolo, limitaciones). Evaluar si se puede publicar; si no, dejar acceso bajo solicitud.
3. **Pesos del modelo** + model card (clases, rango operativo, métricas por bucket, limitaciones).
4. **Prototipo funcional**: Python + webcam para demo; APK Android si el tiempo alcanza.
5. **Informe/paper** de 8–10 páginas con hipótesis, método, resultados, ablaciones, discusión y trabajo futuro.
6. **Video demo** de 3–5 minutos, con consentimiento de los participantes.
7. **Póster/slides** para la presentación final.

---

## 13. Riesgos y mitigaciones

| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| Colectar datos toma más de lo previsto | Alta | Alto | Empezar semana 1; usar sintético; auto-etiquetado; reclutar ayudantes |
| El modelo sigue fallando a 3 m | Media | Alto | Reducir el rango prometido a 1.5 m; SAHI/ROI; dos etapas |
| Conteo de montones es inviable | Alta | Medio | Percepción activa; conteo guiado; no prometer montón cerrado |
| LLM cloud: latencia/costo/privacidad | Media | Medio | Modo offline con reglas; modelo local; caché; nube opcional |
| El agente alucina números | Media | Alto | Herramientas deterministas; validador; pruebas de regresión |
| Reclutamiento de usuarios ciegos | Media | Alto | Contactar INCI y asociaciones; iniciar trámites de ética en semana 2 |
| Aprobación de ética tarda | Media | Alto | Someter protocolo temprano; usar pilotos con videntes mientras tanto |
| Fuga de datos en splits | Media | Alto | Split por escena; test congelado; auditar |
| Cambio de billetes/denominaciones | Baja | Medio | Lista de clases modular; actualizar dataset |
| Scope creep | Alta | Alto | MVP definido; gates; "fuera de alcance" escrito |
| Hardware limitado | Media | Medio | Teléfono de gama media como objetivo; desktop para demo |
| Expectativa de detectar falsificaciones | Media | Alto | Decirlo explícitamente: fuera de alcance; no prometer autenticidad |

---

## 14. Presupuesto estimado

| Ítem | Costo aproximado | Nota |
|---|---:|---|
| GPU (Colab Pro+ o cluster) | USD 50–100 | 100–200 GPU-horas |
| Almacenamiento | USD 0–20 | 50 GB; disco local/universidad |
| APIs LLM/VLM | USD 20–50 | Experimentos, no producción |
| Trípode, luces, fondos | USD 50–80 | Captura reproducible |
| Pruebas con usuarios | USD 100–200 | Transporte/refrigerios/compensación |
| Impresión de réplicas de billetes | USD 20–40 | Casos extremos, marcadas como sintéticas |
| **Total** | **USD 240–490** | Ajustable; mucho se puede reutilizar |

---

## 15. Alineación con TAM (por qué esto es un proyecto de teoría, no solo una app)

| Concepto del curso | Dónde aparece en el proyecto |
|---|---|
| Riesgo empírico y generalización | Brecha entre validación close-up y test a distancia |
| Cambio de distribución (covariate shift) | Escala, ángulo, luz, fondo, dispositivo |
| Sesgo-varianza y capacidad | YOLOv8n vs s; learning curves |
| Aumentación como regularización | Multi-escala, copy-paste, fotométrica |
| Clasificación fina y desbalance | 10k/20k/50k; 100k fácil; 1k escaso |
| Calibración | ECE, reliability diagrams, temperature scaling |
| Predicción selectiva / abstención | Curva riesgo-cobertura; "no estoy seguro" |
| Evaluación estadística | 3 semillas, bootstrap, McNemar, tamaños de efecto |
| Agentes y tool use | LLM + funciones; alucinación; evaluación |
| Multimodalidad | VLM directo vs pipeline especializado |
| Ética y HCI | Usuarios ciegos, privacidad, consentimiento |

**Pregunta teórica central:** ¿en qué medida el rendimiento de un detector de billetes a distancia está limitado por la resolución de entrada, por la distribución de escalas del dataset, o por la capacidad del modelo? La respuesta no es obvia y se puede medir con las ablaciones propuestas.

---

## 16. Decisiones que conviene cerrar antes de empezar

Estas no son preguntas para mí; son decisiones de alcance que el plan asume. Si alguna cambia, se ajusta el cronograma.

1. **¿Billetes solos o también monedas?** Recomendación: solo billetes en el MVP; monedas como extensión. CopReader ya cubre monedas; el valor diferencial está en el conteo de billetes.
2. **¿Rango máximo?** Recomendación: 1.5 m como objetivo principal, 3 m como extendido. No prometer más.
3. **¿Plataforma?** Recomendación: prototipo Python/desktop para la investigación; APK Android para la demo si el tiempo alcanza. No empezar por Android.
4. **¿Agente cloud o local?** Recomendación: híbrido. Percepción y aritmética locales; LLM cloud opcional para conversación; fallback de reglas offline.
5. **¿Estudio con usuarios?** Recomendación: sí, piloto de 5 y final de 10–15, con aprobación de ética. Sin esto, el proyecto pierde la mitad de su contribución.
6. **¿Publicar el dataset?** Recomendación: documentarlo y evaluar licencia; si no se puede publicar, dejarlo bajo solicitud con datasheet.
7. **¿Autenticidad?** Recomendación: fuera de alcance. La autenticación requiere UV, infrarrojo, textura de intaglio; una cámara RGB no es suficiente. Decirlo en la app y en el informe.

---

## 17. Referencias y recursos

### Trabajos y datasets

1. Bolaños-Fernández, C., & Bacca-Cortes, E. B. (2024). *Mobile Application for Recognizing Colombian Currency with Audio Feedback for Visually Impaired People*. Ingeniería, 29(2), e21408. https://doi.org/10.14483/23448393.21408
2. Pachón-Suescún, C., Ballesteros, D. M., & Renza, D. (2021). *Original and counterfeit Colombian peso banknotes* [Dataset]. Mendeley Data, V2. https://doi.org/10.17632/tj8kvrbfz6.2
3. Roboflow Universe. *Colombian Bills Detection* (2.878 imágenes, 6 clases). https://universe.roboflow.com/billetes-c8dsw/colombian-bills-detection-qvn3v
4. Cash Reader. *Money reader for the blind and visually impaired*. https://cashreader.app
5. Be My Eyes. *Be My AI*. https://www.bemyeyes.com
6. Microsoft. *Seeing AI*. https://www.microsoft.com/en-us/ai/seeing-ai
7. Envision. *Envision Glasses*. https://www.letsenvision.com
8. OrCam. *OrCam MyEye*. https://www.orcam.com

### Detección de objetos y conteo

9. Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*. ICIP 2022. arXiv:2202.06934
10. Ghiasi, G., et al. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*. CVPR 2021. arXiv:2012.07177
11. Zhang, Y., et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. arXiv:2110.06864
12. Ultralytics. *YOLO11 documentation* (tabla de modelos y tareas OBB). https://docs.ultralytics.com/models/yolo11/
13. Ultralytics. *YOLOv8 documentation*. https://docs.ultralytics.com/models/yolov8/
14. *Occlusion-Aware Training for Robust Vision-Based Money Counting Using a Two-Stage Pipeline*. Springer (capítulo reciente). https://www.springerprofessional.de/en/occlusion-aware-training-for-robust-vision-based-money-counting-/53490618

### Asistencia visual, incertidumbre y voz

15. Mosca, N., et al. (2026). *VISTA: A Multimodal Egocentric Benchmark for Goal-Oriented Perception and Assistance to Blind and Low-Vision Users*. arXiv:2610.22822
16. Angelopoulos, A. N., & Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511
17. Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). arXiv:2212.04356
18. Rhasspy. *Piper TTS*. https://github.com/rhasspy/piper

### Contexto colombiano

19. Banco de la República. *Nueva familia de billetes: preguntas y respuestas* (tamaños y elementos táctiles). https://www.banrep.gov.co/es/nueva-familia-billetes-preguntas
20. Banco de la República. *Marca táctil en los billetes*. https://www.banrep.gov.co/es/node/31529
21. Banco de la República. *Billetes en circulación*. https://www.banrep.gov.co/es/billetes-monedas/billetes-en-circulacion
22. Instituto Nacional para Ciegos (INCI). https://www.inci.gov.co

---

## Anexo A — Protocolo de captura (resumen operativo)

1. **Preparación:** teléfono con cámara limpia, trípode, cinta métrica, fondos, lámpara, tarjetas de distancia.
2. **Por escena:** elegir denominación, cara, distancia, ángulo, luz, contexto y fondo; registrar en una hoja/JSON.
3. **Captura:** 1 foto + 5 s de video por combinación; mover ligeramente para variar; no cambiar la distancia durante el video.
4. **Repeticiones:** 2 tomas por celda; descartar las borrosas en la revisión.
5. **Negativos:** 10 % del total; manos vacías, recibos, otras monedas, otros billetes.
6. **Post-proceso:** extraer frames cada 0.5 s; eliminar duplicados; renombrar con `{denom}_{face}_{dist}_{angle}_{light}_{context}_{scene}_{i}.jpg`.
7. **Anotación:** cajas; `occluded`; `truncated`; clase; revisión del 10 %.
8. **Split:** por `scene`; test congelado; OOD aparte.

## Anexo B — Esquema JSON del scan

```json
{
  "scan_id": "uuid",
  "timestamp": "ISO-8601",
  "device": "phone-model",
  "mode": "single|video|guided",
  "bills": [
    {
      "denomination": 20000,
      "count": 2,
      "confidence": 0.94,
      "bbox": [x1, y1, x2, y2],
      "occluded": false
    }
  ],
  "total": 110000,
  "stable": true,
  "abstained": false,
  "warnings": [],
  "latency_ms": 420
}
```

## Anexo C — Guion de prueba de usuario (resumen)

1. **Tarea 1 — billete único:** "Te doy un billete. Decime cuánto es."
2. **Tarea 2 — tres billetes abanicados:** "Contá estos tres."
3. **Tarea 3 — pago:** "Pagá 85.000 con estos billetes."
4. **Tarea 4 — cambio:** "Te devolvieron este cambio. Verificá si está bien."
5. **Tarea 5 — ledger:** "¿Cuánto gastaste hoy?"
6. **Tarea 6 — re-scan:** "No estoy seguro; mostrame otra vez."
7. **Entrevista:** ¿qué te resultó fácil/difícil? ¿confiarías? ¿qué cambiarías? ¿lo usarías en público?

## Anexo D — Checklist de ética

- [ ] Protocolo aprobado por el comité de ética.
- [ ] Consentimiento informado leído y firmado (o registrado en audio).
- [ ] Participantes informados de que pueden retirarse en cualquier momento.
- [ ] No se graban rostros ni datos personales.
- [ ] Números de serie difuminados si aparecen.
- [ ] Almacenamiento cifrado y acceso restringido.
- [ ] Compensación y acompañamiento.
- [ ] Resultados compartidos con los participantes si lo solicitan.

---

**Nota final:** este plan es una hipótesis de trabajo, no una camisa de fuerza. La primera semana puede cambiar la prioridad: si el diagnóstico muestra que el problema es capacidad y no resolución, se ajusta el orden. Lo importante es no saltar a "un modelo más grande" sin medir. La ciencia está en aislar la causa; la ingeniería, en construir el sistema que ayude.
