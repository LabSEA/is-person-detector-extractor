from is_wire.core import Channel, Message, Logger, ZipkinTracing
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Full, Empty
from is_msgs.image_pb2 import Image, ObjectAnnotations
from threading import Event
from ultralytics import YOLO
from reid import ReidConfig, create_reid, prepare_reid
from latest_frame import LatestFrameReceiver
import urllib.request
import numpy as np
import argparse
import fcntl
import hashlib
import signal
import re
import shutil
import torch
import time
import cv2
import os
import tempfile
import unicodedata
import zipfile

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_VERSION        = os.getenv("MODEL_VERSION", "yolo26x-pose")
MODEL_FORMAT         = os.getenv("MODEL_FORMAT", "engine").strip().lower().lstrip(".")
ENGINE_PRECISION     = os.getenv("ENGINE_PRECISION", "fp16").strip().lower()
MODELS_DIR           = os.getenv("MODELS_DIR", "/app/models")
MODEL_PT_PATH        = f"{MODELS_DIR}/{MODEL_VERSION}.pt"
BROKER_URI           = os.getenv("BROKER_URI", "amqp://guest:guest@rabbitmq:5672")
MODEL_URL            = os.getenv("MODEL_URL", "").strip()
MODEL_SHA256         = os.getenv("MODEL_SHA256", "").strip().lower()
CAMERA_ID            = os.getenv("CAMERA_ID", "1")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.40"))
TRACKER_ENABLED      = os.getenv("TRACKER_ENABLED", "0").strip().lower() not in {"0", "false", "no"}
TRACKER_CONFIG       = os.getenv("TRACKER_CONFIG", "/app/bytetrack.yaml")
MODEL_WARMUP_RUNS    = int(os.getenv("MODEL_WARMUP_RUNS", "25"))
ZIPKIN_HOST          = os.getenv("ZIPKIN_HOST", "http://zipkin:9411/api/v2/spans")
FRAME_TRACE_SAMPLE_RATIO = float(os.getenv("FRAME_TRACE_SAMPLE_RATIO", "0.01"))
STREAM_EXPIRATION_SECONDS = float(os.getenv("STREAM_EXPIRATION_SECONDS", "2.0"))
IOU                  = float(os.getenv("IOU", "0.7"))
VISUALIZATION_ENABLED = os.getenv("VISUALIZATION_ENABLED", "0").strip().lower() not in {"0", "false", "no"}
VISUALIZATION_QUALITY = int(os.getenv("VISUALIZATION_QUALITY", "80"))
# 854x480 (16:9) keeps the annotated stream useful in the viewer while
# leaving the full-resolution frame untouched for YOLO inference.
VISUALIZATION_MAX_WIDTH = int(os.getenv("VISUALIZATION_MAX_WIDTH", "854"))
REID_ENABLED          = os.getenv("REID_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
REID_MODEL_FORMAT     = os.getenv("REID_MODEL_FORMAT", MODEL_FORMAT).strip().lower().lstrip(".")
REID_ENGINE_PRECISION = os.getenv("REID_ENGINE_PRECISION", "fp16").strip().lower()
REID_MODEL_NAME       = os.getenv("REID_MODEL_NAME", "osnet_ain_x1_0")
REID_MODEL_PATH       = os.getenv("REID_MODEL_PATH", "").strip() or None
REID_BATCH_SIZE       = max(1, int(os.getenv("REID_BATCH_SIZE", "16")))
STARTED_PATH          = os.getenv("STARTED_PATH", "/tmp/detector.started")
LIVENESS_PATH         = os.getenv("LIVENESS_PATH", "/tmp/detector.live")
READINESS_PATH        = os.getenv("READINESS_PATH", "/tmp/detector.ready")
LAST_FRAME_PATH       = os.getenv("LAST_FRAME_PATH", "/tmp/detector.last-frame")


def _slugify(value: str) -> str:
    """Converte um identificador externo em um sufixo seguro para arquivo/log."""
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    return slug or "unknown"


def _gpu_identity() -> tuple[str, str, int | None]:
    """Retorna nome, sufixo estável e índice da GPU lógica selecionada."""
    if not torch.cuda.is_available():
        return "CPU", "cpu", None

    try:
        index = torch.cuda.current_device()
        name = torch.cuda.get_device_name(index).strip() or "CUDA"
    except Exception:
        # A indisponibilidade do nome não deve impedir o detector de iniciar.
        index = 0
        name = "CUDA"

    # Em containers, o runtime normalmente expõe o UUID em
    # CUDA_VISIBLE_DEVICES/NVIDIA_VISIBLE_DEVICES. Quando disponível, ele
    # diferencia duas placas com o mesmo modelo; caso contrário, o índice
    # lógico mantém o identificador determinístico.
    visible_token = f"index-{index}"
    for variable in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        visible = os.getenv(variable, "").strip()
        if not visible or visible.lower() in {"all", "none", "void"}:
            continue
        devices = [item.strip() for item in visible.split(",") if item.strip()]
        if index < len(devices):
            visible_token = devices[index]
            break

    suffix = f"gpu-{_slugify(name)}-{_slugify(visible_token)}"
    return name, suffix, index


GPU_NAME, GPU_SUFFIX, GPU_INDEX = _gpu_identity()
DEVICE               = GPU_INDEX if GPU_INDEX is not None else "cpu"
REID_DEVICE          = f"cuda:{GPU_INDEX}" if GPU_INDEX is not None else "cpu"
MODEL_ENGINE_PATH    = f"{MODELS_DIR}/{MODEL_VERSION}.{ENGINE_PRECISION}.{GPU_SUFFIX}.engine"
if MODEL_FORMAT not in {"engine", "pt"}:
    raise ValueError(
        f"Unsupported MODEL_FORMAT={MODEL_FORMAT!r}; use 'engine' or 'pt'"
    )
MODEL_PATH           = MODEL_ENGINE_PATH if MODEL_FORMAT == "engine" else MODEL_PT_PATH
MODEL_LOCK_PATH      = f"{MODELS_DIR}/{MODEL_VERSION}.{ENGINE_PRECISION}.{GPU_SUFFIX}.lock"
MODEL_DOWNLOAD_LOCK_PATH = f"{MODELS_DIR}/{MODEL_VERSION}.download.lock"
SERVICE_NAME         = f"Skeleton.{CAMERA_ID}.Detector"

# Conexões do esqueleto COCO-17 usadas pelo modelo YOLO Pose.
POSE_CONNECTIONS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

# ── Observability ─────────────────────────────────────────────────────────────
def create_exporter(service_name: str, zipkin_host: str, log: Logger) -> ZipkinTracing:
    endpoint = zipkin_host if "/" in zipkin_host.rstrip("/").split("://")[-1] else f"{zipkin_host}/api/v2/spans"
    tracing = ZipkinTracing(
        service_name=service_name,
        service_instance_id=f"camera-{CAMERA_ID}-{GPU_SUFFIX}",
        endpoint=endpoint,
        sample_ratio=FRAME_TRACE_SAMPLE_RATIO,
        resource_attributes={
            "camera.id": CAMERA_ID,
            "detector.model": MODEL_VERSION,
            "detector.model_format": MODEL_FORMAT,
            "gpu.name": GPU_NAME,
            "gpu.index": GPU_INDEX if GPU_INDEX is not None else -1,
            "deployment.environment": "kubernetes",
        },
    )
    log.info(
        "Zipkin exporter created: endpoint={} sample_ratio={}",
        endpoint,
        FRAME_TRACE_SAMPLE_RATIO,
    )
    return tracing


# ── Utilities ─────────────────────────────────────────────────────────────────
def to_np(img: Image) -> np.ndarray:
    if not img.data:
        return np.array([], dtype=np.uint8)
    buf   = np.frombuffer(img.data, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return np.array([], dtype=np.uint8)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def checkpoint_is_valid(path: str) -> bool:
    try:
        with open(path, "rb") as checkpoint:
            prefix = checkpoint.read(4)
            if not prefix:
                return False
            checkpoint.seek(0)
            if MODEL_SHA256:
                digest = hashlib.sha256()
                for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    digest.update(chunk)
                return digest.hexdigest() == MODEL_SHA256
            if b"PK\x03\x04".startswith(prefix):
                return zipfile.is_zipfile(checkpoint)
            # Checkpoints PyTorch legados também podem usar um formato sem ZIP.
            return True
    except FileNotFoundError:
        return False


def verify_pt() -> None:
    """Valida o checkpoint em cache ou publica um novo download completo."""
    if MODEL_SHA256 and not re.fullmatch(r"[0-9a-f]{64}", MODEL_SHA256):
        raise ValueError("MODEL_SHA256 must contain 64 hexadecimal characters")
    if checkpoint_is_valid(MODEL_PT_PATH):
        return
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODEL_DOWNLOAD_LOCK_PATH, "w", encoding="utf-8") as download_lock:
        fcntl.flock(download_lock, fcntl.LOCK_EX)
        if checkpoint_is_valid(MODEL_PT_PATH):
            return
        if not MODEL_URL:
            raise RuntimeError(f"Model file missing or invalid and MODEL_URL is empty: {MODEL_PT_PATH}")
        # O diretório temporário fica no mesmo volume para permitir rename atômico.
        with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=MODELS_DIR) as download_dir:
            downloaded_path = os.path.join(download_dir, os.path.basename(MODEL_PT_PATH))
            urllib.request.urlretrieve(MODEL_URL, downloaded_path)
            if not checkpoint_is_valid(downloaded_path):
                raise RuntimeError(f"Downloaded checkpoint failed validation: {MODEL_PT_PATH}")
            os.replace(downloaded_path, MODEL_PT_PATH)


def verify_engine() -> None:
    """Garante que exista um engine TensorRT compatível com a GPU atual."""
    # O PVC legado pode ser somente leitura para o UID não-root. Se o engine
    # já existe, não é necessário criar/alterar o lock para validá-lo.
    if os.path.exists(MODEL_ENGINE_PATH):
        return
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODEL_LOCK_PATH, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if os.path.exists(MODEL_ENGINE_PATH):
            return
        # O .pt é compartilhado por todas as GPUs e possui lock próprio.
        verify_pt()
        if DEVICE == "cpu":
            raise RuntimeError(f"Cannot export engine on CPU: {MODEL_ENGINE_PATH}")
        # O exporter do Ultralytics usa o nome do .pt como nome do .engine.
        # Exportar a partir de uma cópia temporária já sufixada evita que
        # processos usando GPUs diferentes concorram pelo mesmo arquivo
        # intermediário `${MODEL_VERSION}.engine`.
        with tempfile.TemporaryDirectory(
            prefix=f".{_slugify(MODEL_VERSION)}.{GPU_SUFFIX}.",
            dir=MODELS_DIR,
        ) as export_dir:
            export_model_path = os.path.join(export_dir, f"{MODEL_VERSION}.{GPU_SUFFIX}.pt")
            shutil.copy2(MODEL_PT_PATH, export_model_path)
            model = YOLO(export_model_path, verbose=False)
            exported_path = model.export(
                format="engine",
                dynamic=False,
                batch=1,
                half=ENGINE_PRECISION == "fp16",
            )
            if exported_path is None:
                raise RuntimeError("Engine exporter returned no output path")
            exported_path = os.fspath(exported_path)
            if not os.path.exists(exported_path):
                raise RuntimeError(f"Engine export failed: {exported_path}")
            os.replace(exported_path, MODEL_ENGINE_PATH)

        if not os.path.exists(MODEL_ENGINE_PATH):
            raise RuntimeError(f"Engine export failed: {MODEL_ENGINE_PATH}")


def reid_config() -> ReidConfig:
    return ReidConfig(
        model_name=REID_MODEL_NAME,
        model_path=REID_MODEL_PATH,
        model_format=REID_MODEL_FORMAT,
        precision=REID_ENGINE_PRECISION,
        batch_size=REID_BATCH_SIZE,
        models_dir=MODELS_DIR,
        gpu_suffix=GPU_SUFFIX,
        device=REID_DEVICE,
    )


def verify_reid() -> None:
    """Prepara o OSNet somente quando a extração de embeddings está habilitada."""
    if REID_ENABLED:
        prepare_reid(reid_config())


def verify_model() -> None:
    """Prepara os artefatos selecionados por MODEL_FORMAT e pelo ReID."""
    if MODEL_FORMAT == "engine":
        verify_engine()
    else:
        verify_pt()
    verify_reid()


# ── Detector ──────────────────────────────────────────────────────────────────
class SkeletonsDetector:
    def __init__(self, model_path: str):
        self._model          = YOLO(model_path, verbose=False)
        self._use_tracker    = TRACKER_ENABLED
        self._tracker_config = TRACKER_CONFIG
        self._reid = None
        if REID_ENABLED:
            self._reid = create_reid(reid_config())
        dummy = np.zeros((640, 480, 3), dtype=np.uint8)
        with torch.inference_mode():
            for _ in range(max(0, MODEL_WARMUP_RUNS)):
                self._model.predict(dummy, device=DEVICE, verbose=False)
            if self._reid is not None:
                self._reid([dummy])

    def detect(self, frame: np.ndarray):
        with torch.inference_mode():
            if self._use_tracker:
                return self._model.track(
                    frame,
                    conf=CONFIDENCE_THRESHOLD,
                    iou=IOU,
                    device=DEVICE,
                    verbose=False,
                    persist=True,
                    tracker=self._tracker_config,
                )[0]

            return self._model.predict(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU,
                device=DEVICE,
                verbose=False,
            )[0]

    @staticmethod
    def extract_arrays(result):
        boxes     = getattr(result, "boxes",     None)
        keypoints = getattr(result, "keypoints", None)

        bboxes = (
            boxes.xyxy.cpu().numpy().astype(np.int32)
            if boxes is not None
            else np.empty((0, 4), dtype=np.int32)
        )
        kpts_all = (
            keypoints.data.cpu().numpy().astype(np.int32)
            if keypoints is not None and keypoints.data is not None
            else np.empty((0, 0, 0), dtype=np.int32)
        )
        confs = (
            boxes.conf.cpu().numpy().astype(np.float32)
            if boxes is not None
            else np.empty((0,), dtype=np.float32)
        )
        track_ids = (
            boxes.id.cpu().numpy().astype(np.int32).reshape(-1)
            if boxes is not None and boxes.id is not None
            else None
        )
        kp_scores = (
            keypoints.conf.cpu().numpy().astype(np.float32)
            if keypoints is not None and keypoints.conf is not None
            else None
        )

        return bboxes, kpts_all, confs, track_ids, kp_scores

    def extract_embeddings(self, frame: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
        """Extrai um vetor ReID normalizado para cada bounding box."""
        if self._reid is None or len(bboxes) == 0:
            return np.empty((len(bboxes), 0), dtype=np.float32)

        crops = []
        for x1, y1, x2, y2 in bboxes:
            left = max(0, min(frame.shape[1] - 1, int(x1)))
            top = max(0, min(frame.shape[0] - 1, int(y1)))
            right = max(left + 1, min(frame.shape[1], int(x2)))
            bottom = max(top + 1, min(frame.shape[0], int(y2)))
            crop = frame[top:bottom, left:right]
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        vectors = []
        for start in range(0, len(crops), REID_BATCH_SIZE):
            batch = self._reid(crops[start:start + REID_BATCH_SIZE])
            batch = torch.as_tensor(batch, device="cpu", dtype=torch.float32)
            batch = torch.nn.functional.normalize(batch, p=2, dim=1)
            vectors.append(batch.numpy())
        return np.concatenate(vectors, axis=0)

    def build_annotations(
        self,
        bboxes:     np.ndarray,
        kpts_all:   np.ndarray,
        confs:      np.ndarray,
        track_ids:  np.ndarray | None,
        kp_scores:  np.ndarray | None,
        embeddings: np.ndarray,
        image_shape: tuple,
    ) -> ObjectAnnotations:
        obs = ObjectAnnotations()
        obs.resolution.width  = image_shape[1]
        obs.resolution.height = image_shape[0]

        n = len(bboxes)
        if n == 0:
            return obs

        for i in range(n):
            bbox = bboxes[i]
            kpts = kpts_all[i]
            obj  = obs.objects.add()

            v1, v2 = obj.region.vertices.add(), obj.region.vertices.add()
            v1.x, v1.y = int(bbox[0]), int(bbox[1])
            v2.x, v2.y = int(bbox[2]), int(bbox[3])

            scores = kp_scores[i] if kp_scores is not None and i < len(kp_scores) else None

            # cache do método add para evitar lookup de atributo a cada iteração
            add_kp = obj.keypoints.add
            for kid in range(len(kpts)):
                kx, ky  = int(kpts[kid, 0]), int(kpts[kid, 1])
                part     = add_kp()
                part.id  = kid + 1
                part.position.x = kx
                part.position.y = ky
                part.score = float(scores[kid]) if scores is not None and kid < len(scores) else 0.0

            obj.id    = int(track_ids[i]) if track_ids is not None and i < len(track_ids) else i
            obj.label = ""
            obj.score = float(confs[i]) if i < len(confs) else 0.0
            if i < len(embeddings):
                obj.embedding.extend(embeddings[i].tolist())

        return obs


def annotate_frame(frame: np.ndarray, result) -> np.ndarray:
    """Cria uma cópia anotada sem modificar o frame usado na detecção."""
    annotated = frame.copy()
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    if boxes is None:
        return annotated

    xyxy = boxes.xyxy.cpu().numpy().astype(np.int32)
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None
    ids = boxes.id.cpu().numpy().astype(np.int32).reshape(-1) if boxes.id is not None else None
    kpts = keypoints.data.cpu().numpy().astype(np.int32) if keypoints is not None and keypoints.data is not None else None

    for i, bbox in enumerate(xyxy):
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"person {float(confs[i]):.2f}" if confs is not None else "person"
        if ids is not None and i < len(ids):
            label = f"id={int(ids[i])} {label}"
        cv2.putText(annotated, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
        if kpts is not None and i < len(kpts):
            person_kpts = kpts[i]
            for start, end in POSE_CONNECTIONS:
                if start >= len(person_kpts) or end >= len(person_kpts):
                    continue
                x1k, y1k, *_ = person_kpts[start]
                x2k, y2k, *_ = person_kpts[end]
                if x1k > 0 and y1k > 0 and x2k > 0 and y2k > 0:
                    cv2.line(annotated, (int(x1k), int(y1k)), (int(x2k), int(y2k)), (255, 170, 0), 2, cv2.LINE_AA)
            for x, y, *_ in person_kpts:
                if x > 0 and y > 0:
                    cv2.circle(annotated, (int(x), int(y)), 3, (0, 140, 255), -1)
    return annotated


class VisualizationPublisher:
    """Publica somente o frame visual mais recente, sem bloquear o detector."""
    def __init__(self, broker_uri: str, camera_id: str, log: Logger):
        self._queue = Queue(maxsize=1)
        self._broker_uri = broker_uri
        self._camera_id = camera_id
        self._log = log
        self._stop = Event()
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._future = self._worker.submit(self._run)

    def submit(self, frame: np.ndarray, result, source: Image) -> None:
        metadata = Image()
        metadata.header.CopyFrom(source.header)
        metadata.sequence = source.sequence
        metadata.timestamp_source = source.timestamp_source
        item = (frame, result, metadata)
        try:
            self._queue.put_nowait(item)
        except Full:
            try:
                self._queue.get_nowait()
            except Exception:
                pass
            try:
                self._queue.put_nowait(item)
            except Full:
                pass

    def close(self) -> None:
        self._stop.set()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _run(self) -> None:
        topic = f"SkeletonDetector.{self._camera_id}.Frame"
        channel = None
        backoff = 1.0
        while not self._stop.is_set():
            try:
                frame, result, source = self._queue.get(timeout=0.5)
            except Empty:
                continue
            try:
                if channel is None:
                    channel = Channel(uri=self._broker_uri)
                annotated = annotate_frame(frame, result)
                if VISUALIZATION_MAX_WIDTH > 0 and annotated.shape[1] > VISUALIZATION_MAX_WIDTH:
                    height = int(annotated.shape[0] * VISUALIZATION_MAX_WIDTH / annotated.shape[1])
                    annotated = cv2.resize(annotated, (VISUALIZATION_MAX_WIDTH, height), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), VISUALIZATION_QUALITY]
                )
                if not ok:
                    continue
                image = Image()
                image.data = encoded.tobytes()
                image.header.CopyFrom(source.header)
                image.sequence = source.sequence
                image.timestamp_source = source.timestamp_source
                msg = Message()
                msg.topic = topic
                msg.created_at = time.time()
                msg.pack(image)
                channel.publish_stream(
                    msg,
                    topic=topic,
                    expiration=STREAM_EXPIRATION_SECONDS,
                )
                backoff = 1.0
            except Exception as exc:
                self._log.warn("Visualização falhou: {}", exc)
                if channel is not None:
                    channel.close()
                channel = None
                self._stop.wait(backoff)
                backoff = min(backoff * 2.0, 30.0)
        if channel is not None:
            channel.close()


# ── Main loop ─────────────────────────────────────────────────────────────────
def run_inference() -> None:
    log      = Logger(name=SERVICE_NAME)

    def clear_health() -> None:
        for path in (STARTED_PATH, LIVENESS_PATH, READINESS_PATH, LAST_FRAME_PATH):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log.warn("Não foi possível limpar healthcheck: {}", exc)

    clear_health()
    log.info(
        "Modelo selecionado: format={} path={} gpu={} index={} device={}",
        MODEL_FORMAT,
        MODEL_PATH,
        GPU_NAME,
        GPU_INDEX if GPU_INDEX is not None else "-",
        DEVICE,
    )
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Selected model file not found: {MODEL_PATH}. "
            "Run with --mode verify-model before inference."
        )
    detector = SkeletonsDetector(MODEL_PATH)
    log.info("Extractor OSNet: enabled={} format={} precision={}",
             REID_ENABLED, REID_MODEL_FORMAT, REID_ENGINE_PRECISION)
    exporter = create_exporter(SERVICE_NAME, ZIPKIN_HOST, log)

    det_topic        = f"SkeletonDetector.{CAMERA_ID}.Detection"
    stop_event       = Event()

    # Thread dedicada para publish — remove latência de rede do caminho crítico
    publisher = ThreadPoolExecutor(max_workers=1)
    pub_queue = Queue(maxsize=1)

    def publish_detections() -> None:
        channel_pub = None
        backoff = 1.0
        while not stop_event.is_set():
            try:
                det_msg = pub_queue.get(timeout=0.5)
                if channel_pub is None:
                    channel_pub = Channel(uri=BROKER_URI)
                tracer = exporter.tracer(span_context=det_msg.extract_tracing())
                with tracer.span(name="detection_publish") as publish_span:
                    publish_span.add_attribute(
                        "messaging.queue_wait_ms",
                        round((time.time() - det_msg.created_at) * 1000, 2),
                    )
                    channel_pub.publish_stream(
                        det_msg,
                        topic=det_topic,
                        expiration=STREAM_EXPIRATION_SECONDS,
                    )
                backoff = 1.0
            except Empty:
                continue
            except Exception as exc:
                log.warn("Publicação de detecção falhou: {}", exc)
                if channel_pub is not None:
                    channel_pub.close()
                channel_pub = None
                stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 30.0)
        if channel_pub is not None:
            channel_pub.close()

    publisher_future = publisher.submit(publish_detections)
    visualizer = VisualizationPublisher(BROKER_URI, CAMERA_ID, log) if VISUALIZATION_ENABLED else None
    receiver = LatestFrameReceiver(BROKER_URI, CAMERA_ID, log)

    def touch_health(path: str) -> None:
        try:
            with open(path, "w", encoding="ascii") as health:
                health.write(str(time.time()))
        except OSError as exc:
            log.warn("Não foi possível atualizar healthcheck: {}", exc)

    def request_stop(_signum=None, _frame=None) -> None:
        stop_event.set()
        receiver.stop()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not stop_event.is_set() and not receiver.ready.wait(0.1):
            if receiver.future.done():
                raise RuntimeError(f"Worker de recepção terminou: {receiver.future.exception()}")
        if stop_event.is_set():
            return
        touch_health(STARTED_PATH)
        next_health_update = 0.0
        last_replaced_total = 0
        while not stop_event.is_set():
            if receiver.future.done():
                raise RuntimeError(f"Worker de recepção terminou: {receiver.future.exception()}")
            if publisher_future.done():
                error = publisher_future.exception()
                raise RuntimeError(f"Worker de publicação terminou: {error}")
            if visualizer is not None and visualizer._future.done():
                error = visualizer._future.exception()
                raise RuntimeError(f"Worker de visualização terminou: {error}")
            now = time.monotonic()
            if now >= next_health_update:
                touch_health(LIVENESS_PATH)
                if receiver.ready.is_set():
                    touch_health(READINESS_PATH)
                next_health_update = now + 1.0
            try:
                incoming = receiver.buffer.get(timeout=0.1)
            except Empty:
                continue
            if incoming is None:
                continue
            msg = incoming.message
            input_wait_ms = (time.perf_counter() - incoming.received_at) * 1000
            replaced_since_last = incoming.replaced_total - last_replaced_total
            last_replaced_total = incoming.replaced_total

            tracer = exporter.tracer(span_context=msg.extract_tracing())
            span = tracer.start_span(name="frame_pipeline")
            try:
                span.add_attribute("frame.input_wait_ms", round(input_wait_ms, 2))
                span.add_attribute("frame.input_received_total", incoming.received_total)
                span.add_attribute("frame.input_replaced_total", incoming.replaced_total)
                span.add_attribute("frame.input_replaced_since_last", replaced_since_last)
                decode_started = time.perf_counter()
                image_msg = msg.unpack(Image)
                frame = to_np(image_msg)
                if frame.size == 0:
                    span.add_attribute("frame.drop_reason", "decode_failed")
                    continue
                decode_ms = (time.perf_counter() - decode_started) * 1000

                span.add_attribute("camera.id", CAMERA_ID)
                span.add_attribute("frame.sequence", int(image_msg.sequence))
                span.add_attribute("frame.timestamp_source", int(image_msg.timestamp_source))
                span.add_attribute("frame.bytes", len(image_msg.data))
                span.add_attribute("frame.width", frame.shape[1])
                span.add_attribute("frame.height", frame.shape[0])
                span.add_attribute("frame.decode_ms", round(decode_ms, 2))

                detection_started = time.perf_counter()
                result = detector.detect(frame)
                detection_ms = (time.perf_counter() - detection_started) * 1000
                bboxes, kpts_all, confs, track_ids, kp_scores = detector.extract_arrays(result)
                embedding_started = time.perf_counter()
                embeddings = detector.extract_embeddings(frame, bboxes)
                embedding_ms = (time.perf_counter() - embedding_started) * 1000

                pack_started = time.perf_counter()
                obs = detector.build_annotations(
                    bboxes,
                    kpts_all,
                    confs,
                    track_ids,
                    kp_scores,
                    embeddings,
                    frame.shape,
                )
                obs.image_sequence = image_msg.sequence
                # Keep the legacy int64 field for consumers that use it as a sequence.
                if obs.image_sequence < 2**63:
                    obs.frame_id = obs.image_sequence
                if image_msg.HasField("header"):
                    obs.header.CopyFrom(image_msg.header)
                det_msg = Message()
                det_msg.topic = det_topic
                det_msg.created_at = time.time()
                det_msg.metadata["timestamp_source"] = image_msg.timestamp_source
                det_msg.inject_tracing(span)
                det_msg.pack(obs)
                pack_ms = (time.perf_counter() - pack_started) * 1000

                try:
                    pub_queue.put_nowait(det_msg)
                except Full:
                    try:
                        pub_queue.get_nowait()
                        pub_queue.put_nowait(det_msg)
                    except (Empty, Full):
                        pass
                    span.add_attribute("detection.replaced_stale", True)

                if visualizer is not None:
                    visualizer.submit(frame, result, image_msg)
                    span.add_attribute("visualization.submitted", True)

                span.add_attribute("model.inference_ms", round(detection_ms, 2))
                span.add_attribute("detection.embedding_ms", round(embedding_ms, 2))
                span.add_attribute("reid.enabled", REID_ENABLED)
                span.add_attribute("reid.model", REID_MODEL_NAME)
                span.add_attribute("reid.model_format", REID_MODEL_FORMAT)
                span.add_attribute("detection.pack_ms", round(pack_ms, 2))
                span.add_attribute("detection.count", len(bboxes))
                span.add_attribute("detection.embedding_dimension", int(embeddings.shape[1]) if embeddings.ndim == 2 else 0)
                span.add_attribute("detection.queue_depth", pub_queue.qsize())
                touch_health(LAST_FRAME_PATH)
            except Exception as exc:
                span.add_attribute("error.type", type(exc).__name__)
                span.add_attribute("error.message", str(exc)[:256])
                log.warn("Falha ao processar frame da câmera {}: {}", CAMERA_ID, exc)
            finally:
                tracer.end_span()
    finally:
        stop_event.set()
        clear_health()
        receiver.close()
        if visualizer is not None:
            visualizer.close()
        publisher.shutdown(wait=True, cancel_futures=True)
        exporter.force_flush(timeout_millis=5000)
        exporter.shutdown()


# ── Entry point ───────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["inference", "verify-model"],
        default=os.getenv("APP_MODE", "inference"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "verify-model":
        verify_model()
    else:
        run_inference()
