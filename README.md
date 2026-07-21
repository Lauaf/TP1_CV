# TP1 - Sistema de Reconocimiento Facial

Implementacion del trabajo practico de reconocimiento facial sobre el template provisto por la catedra.

El proyecto cubre el pipeline completo:

`Deteccion -> Alineacion -> Embeddings -> Comparacion`

## Alcance

Se implementaron las funciones centrales pedidas por la consigna:

- `detect_faces`
- `align_face`
- `extract_embedding_from_face`

Sobre esas funciones se armo un backend asincronico con:

- `POST /insert`
- `POST /insert-batch`
- `POST /predict`
- `GET /status/{job_id}`

## Decisiones tecnicas

- Detector principal: `YuNet`
- Respaldo de deteccion: `Haar Cascade`
- Alineacion:
  - con landmarks cuando estan disponibles
  - con recorte expandido y `resize` cuando no hay landmarks
- Embedder desplegado: `FaceNet` preentrenado con `facenet-pytorch`
- Comparacion: similitud coseno
- Persistencia:
  - JSON por defecto
  - `pgvector` como opcion
- Docker: `opencv-python-headless` (sin dependencias de GUI/`libGL`) y wheels CPU de `torch`/`torchvision`,
  para que el backend arranque en una imagen `slim` sin instalar nada extra y la imagen quede liviana.

La version desplegada prioriza portabilidad, claridad y estabilidad. Se eligio un embedder publico preentrenado para evitar depender de un entrenamiento costoso y poder concentrar el esfuerzo en el pipeline completo, el manejo de desconocidos y la integracion con el template.

## Estructura

- `src/app`: arranque de la API
- `src/lib`: logica del backend
- `src/frontend`: frontend Gradio del template
- `src/web`: interfaz web para demo y ajuste manual
- `data/raw`: dataset propio
- `data/demo`: imagenes de ejemplo para registro e inferencia
- `models`: modelos y assets de deteccion
- `tests`: pruebas basicas
- `train.ipynb`: documentacion tecnica y resultados

## Datos incluidos

En esta copia quedaron disponibles:

- `lau`: 6 imagenes
- `valu`: 11 imagenes

La carpeta canonica de datos es `data/`:

- `data/raw`: dataset propio usado para registro y evaluacion
- `data/demo`: imagenes para pruebas rapidas
- `data/embeddings.json`: store JSON por defecto

## Salidas del sistema

`/predict` genera:

1. un medio procesado descargable
2. un artefacto JSON con:
   - bounding boxes
   - keypoints
   - etiquetas
   - scores de similitud
   - resumen de personas detectadas

En `/status/{job_id}`:

- `link` apunta al medio procesado
- `artifact_url` apunta al JSON
- `source_image_url` apunta a la imagen original cuando aplica

## Interfaces disponibles

El proyecto conserva el frontend Gradio provisto por la catedra en `src/frontend`.

Ademas, la raiz `/` del backend sirve una interfaz mas compacta para:

- registrar una identidad con una sola imagen
- registrar una identidad con una carpeta completa
- ajustar parametros de inferencia
- probar inferencia sobre video
- visualizar el resultado y la respuesta JSON

## Configuracion

La configuracion se toma de variables de entorno y del archivo `.env`.

Variables principales:

- `FACE_DETECTOR_BACKEND`
- `EMBEDDING_BACKEND`
- `SIMILARITY_THRESHOLD`
- `MIN_FACE_AREA_RATIO`
- `MODEL_PATH`
- `USE_PGVECTOR`
- `EMBEDDINGS_PATH`

## Arranque local en Windows

Desde la raiz del proyecto:

```powershell
.\setup_windows.ps1
.\start_windows.ps1
```

Esto:

- crea `.venv`
- instala dependencias
- genera `.env` si no existe
- levanta la API en `http://localhost:8000`

## Arranque manual

```powershell
python run.py
```

## Docker

La consigna exige que el proyecto levante con:

```bash
docker compose build
docker compose up
```

Servicios definidos:

- `backend`
- `postgres`
- `frontend`

La carpeta `data/` de la raiz tambien se monta dentro del contenedor, asi que la ejecucion con Docker usa la misma base JSON y las mismas imagenes de prueba que la ejecucion local.

## Evaluacion en la notebook

`train.ipynb` ya no es solo texto: tiene celdas de codigo que corren el pipeline real
(`src/lib/recognition`) sobre `data/raw` y calculan todo lo de abajo en el momento, sin
numeros pegados a mano.

- **Closed-set**: galeria de 2 imagenes por identidad, holdout con el resto del dataset propio.
  Reporta accuracy, precision/recall macro y matriz de confusion.
- **Open-set (leave-one-identity-out)**: para cada identidad se arma una galeria SOLO con la
  otra identidad y se mide el rechazo como `unknown`. Reemplaza la necesidad de una foto externa
  de un tercero para probar el caso "desconocido".
- Visualizacion de embeddings con PCA y t-SNE.

Los numeros exactos quedan en la salida de la notebook (se recalculan cada vez que se corre) y
van a variar un poco si cambia el dataset o el split.

Para re-ejecutarla con todas las dependencias (incluye `scikit-learn`, `matplotlib`, `jupyter`,
ademas de las de `requirements.txt`):

```powershell
pip install -r requirements.txt -r requirements-notebook.txt
jupyter nbconvert --to notebook --execute --inplace train.ipynb
```

## Pendientes antes de la entrega final

- [x] validar `docker compose build` y `docker compose up` en una sesion limpia (se encontro y
  corrigio un bug real: `opencv-python` sin `libGL` rompia el arranque del backend en Docker;
  ahora usa `opencv-python-headless` y wheels CPU de `torch`, imagen bajo de 2.85GB a 359MB)
- [x] notebook reproducible con metricas calculadas en vivo, no tipeadas a mano
- [x] tests directos para `detect_faces`, `align_face` y `extract_embedding_from_face`
- [ ] dejar cargados los datos finales del equipo si se suma mas dataset propio
- [ ] abrir el pull request de entrega (sin mergear a main)
