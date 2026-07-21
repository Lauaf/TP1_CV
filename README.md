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
  - las imagenes se reducen a un maximo de 1600px de lado antes de detectar (`OpenCVYuNetDetector`)
    y las coordenadas se reescalan de vuelta al tamano original. Sobre fotos de celular de
    resolucion muy alta (4000x6000+) YuNet sin este paso devuelve varias detecciones confusas
    y de baja confianza en vez de una sola cara bien ubicada; redimensionar antes de detectar
    es la practica estandar para evitarlo.
- Respaldo de deteccion: `Haar Cascade`
- Alineacion:
  - transformacion de similitud (rotacion + escala uniforme + traslacion) a 5 puntos de
    referencia fijos tipo ArcFace, calculada con los 5 landmarks que devuelve YuNet
    (`cv2.estimateAffinePartial2D` + `warpAffine`), igual en espiritu a `insightface.face_align.norm_crop`
    pero sin agregar `insightface` como dependencia
  - recorte expandido + `resize` solo como fallback cuando no hay landmarks (deteccion via Haar)
- Embedder desplegado: `FaceNet` preentrenado con `facenet-pytorch`
  - se descarga una sola vez y se cachea en `models/facenet_vggface2.pth` (convencion
    `MODEL_PATH`/`MODEL_NAME` del template): arranques posteriores no dependen de internet
  - el archivo pesa ~112MB y no esta en el repo (`.gitignore`); para no esperar la descarga
    la primera vez, se puede bajar de
    [Google Drive](https://drive.google.com/file/d/10mrNqJuqxaQ7wiJcdVmyvMVtgEURshN6/view?usp=drive_link)
    y colocarlo en `models/facenet_vggface2.pth` antes de levantar el backend
- Comparacion: similitud coseno
- Filtro de calidad: se rechaza el registro de una imagen si la cara alineada da un
  `blur_score` (varianza del Laplaciano) por debajo de `BLUR_THRESHOLD`
- Persistencia:
  - JSON por defecto
  - `pgvector` como opcion
- Docker: `opencv-python-headless` (sin dependencias de GUI/`libGL`) y wheels CPU de `torch`/`torchvision`,
  para que el backend arranque en una imagen `slim` sin instalar nada extra y la imagen quede liviana.

La version desplegada prioriza portabilidad, claridad y estabilidad. Se eligio un embedder publico preentrenado para evitar depender de un entrenamiento costoso y poder concentrar el esfuerzo en el pipeline completo, el manejo de desconocidos y la integracion con el template. En `train.ipynb` (seccion 8) se corre ademas un experimento real de fine-tuning ligero (cabeza de clasificacion sobre embeddings congelados) para no quedarse solo en la justificacion teorica.

## Estructura

- `src/app`: arranque de la API
- `src/lib`: logica del backend
- `src/frontend`: frontend Gradio del template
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

## Interfaz disponible

Se usa el frontend Gradio provisto por la catedra en `src/frontend` (servicio `frontend`,
puerto 8080), tal como pide la consigna. No hay una interfaz web propia por separado: el
backend (`src/app`) solo expone la API.

Pestanas del Gradio:

- **Predecir**: imagen -> `POST /predict` (`source_type=image`)
- **Predecir (video)**: video -> `POST /predict` (`source_type=video`), incluye frames
  procesados, personas detectadas y video anotado descargable
- **Registrar identidad**: imagen individual o carpeta completa -> `POST /insert` / `POST /insert-batch`
- **Estado y resultados**: `GET /status/{job_id}`, muestra la imagen anotada y el JSON crudo

## Configuracion

La configuracion se toma de variables de entorno y del archivo `.env`.

Variables principales:

- `FACE_DETECTOR_BACKEND`
- `EMBEDDING_BACKEND`
- `SIMILARITY_THRESHOLD`
- `MIN_FACE_AREA_RATIO`
- `BLUR_THRESHOLD`
- `MODEL_PATH` / `MODEL_NAME`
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

**Antes de levantarlo**, para no esperar la descarga del modelo (~112MB) la primera vez,
bajarlo de [Google Drive](https://drive.google.com/file/d/10mrNqJuqxaQ7wiJcdVmyvMVtgEURshN6/view?usp=drive_link)
y colocarlo en `models/facenet_vggface2.pth` antes de correr `docker compose up`. Si no se
hace este paso, el sistema lo descarga solo en el primer arranque (necesita internet en ese
momento).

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

## Tests

```powershell
pip install -r requirements.txt -r requirements-test.txt
python -m unittest discover -s tests -v
```

`requirements-test.txt` trae `httpx2`, que `starlette`/`fastapi` necesitan para `TestClient`
y no viene con `requirements.txt`.

## Pendientes antes de la entrega final

- [x] validar `docker compose build` y `docker compose up` en una sesion limpia (se encontro y
  corrigio un bug real: `opencv-python` sin `libGL` rompia el arranque del backend en Docker;
  ahora usa `opencv-python-headless` y wheels CPU de `torch`, imagen bajo de 2.85GB a 359MB)
- [x] notebook reproducible con metricas calculadas en vivo, no tipeadas a mano
- [x] tests directos para `detect_faces`, `align_face` y `extract_embedding_from_face`
- [x] alineacion real por landmarks (antes el codigo intentaba usar `insightface`, que nunca
  estuvo instalado, y siempre caia en un crop simple disfrazado de "alineacion")
- [x] sacar la interfaz web propia (`src/web`) y quedarse solo con el Gradio de la catedra,
  como pide la consigna
- [x] **re-registrar la galeria** (`data/embeddings.json`): 17 imagenes (`lau`: 6, `valu`: 11)
  re-registradas con el alineador nuevo, el filtro de blur y el modelo cacheado
- [x] filtro de calidad por nitidez (`BLUR_THRESHOLD`) en el registro de identidades
- [x] modelo cacheado en `models/` siguiendo la convencion `MODEL_PATH`/`MODEL_NAME` del template
- [x] experimento real de fine-tuning ligero (cabeza de clasificacion) en la notebook, no solo
  descripcion teorica
- [x] demo y justificacion de data augmentation con evidencia visual en la notebook
- [x] prediccion sobre video accesible desde el Gradio (antes solo estaba en el backend)
- [x] `/health` valida tambien que el embedder responda, no solo que exista el modelo YuNet
- [x] `detect_faces` daba bounding boxes mal ubicados en fotos de resolucion muy alta (YuNet sin
  resize previo); corregido y volvio a re-registrarse toda la galeria con el fix
- [x] `pgvector` probado de punta a punta (registrar + predecir); `psycopg`/`pgvector` estaban
  solo en `requirements-optional.txt` y el backend no arrancaba con `USE_PGVECTOR=true` en Docker
- [x] complementar el dataset con datos publicos (LFW) y testear con datos fuera del dataset
  propio (recomendacion de la consigna), documentado en la notebook
- [x] deteccion via `Haar` (sin YuNet) probada explicitamente end to end
- [x] validacion de requests invalidos (422) y `job_id` inexistente (404) probada
- [x] proteccion contra path traversal en `/files/output` y `/files/data` probada
- [x] build y arranque probados desde una copia limpia del working tree (sin cache local, sin
  modelo pre-descargado), simulando lo que recibiria la catedra
- [ ] dejar cargados los datos finales del equipo si se suma mas dataset propio (mas identidades
  ayudarian a que la evaluacion open-set de la notebook sea menos artificial)
- [ ] abrir el pull request de entrega (sin mergear a main)
