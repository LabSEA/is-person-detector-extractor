"""OSNet preparation and inference with PyTorch or TensorRT 10."""
from dataclasses import dataclass
import fcntl
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch


@dataclass(frozen=True)
class ReidConfig:
    model_name: str
    model_path: str | None
    model_format: str
    precision: str
    batch_size: int
    models_dir: str
    gpu_suffix: str
    device: str

    def __post_init__(self):
        if self.model_format not in {"engine", "pt"}:
            raise ValueError("REID_MODEL_FORMAT must be 'engine' or 'pt'")
        if self.precision not in {"fp16", "fp32"}:
            raise ValueError("REID_ENGINE_PRECISION must be 'fp16' or 'fp32'")
        if self.batch_size < 1:
            raise ValueError("REID_BATCH_SIZE must be positive")
        if self.model_path and not Path(self.model_path).is_file():
            raise FileNotFoundError(f"REID_MODEL_PATH not found: {self.model_path}")

    def engine_path(self) -> Path:
        import tensorrt as trt

        # Custom checkpoints, TensorRT versions and batch profiles must not
        # accidentally reuse an engine exported with a different configuration.
        weights = ""
        if self.model_path:
            with open(self.model_path, "rb") as source:
                digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                weights = "." + digest.hexdigest()[:16]
        name = Path(self.model_name).name
        return Path(self.models_dir) / (
            f"{name}{weights}.{self.precision}.batch-{self.batch_size}."
            f"trt-{trt.__version__}.{self.gpu_suffix}.engine"
        )


def _pytorch_extractor(config: ReidConfig, device: str):
    from torchreid.reid.utils import FeatureExtractor

    return FeatureExtractor(
        model_name=config.model_name,
        model_path=config.model_path,
        device=device,
        verbose=False,
    )


class TensorRTExtractor:
    """Keep Torchreid's RGB preprocessing and execute an OSNet engine on CUDA."""

    def __init__(self, config: ReidConfig, engine_path: Path | None = None):
        import tensorrt as trt
        from torchvision import transforms as T

        if not config.device.startswith("cuda"):
            raise RuntimeError("OSNet TensorRT requires CUDA; use REID_MODEL_FORMAT=pt on CPU")
        self.config = config
        self.device = torch.device(config.device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        path = engine_path if engine_path is not None else config.engine_path()
        if not path.is_file():
            raise FileNotFoundError(f"OSNet engine not found: {path}; run --mode verify-model first")
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Unable to deserialize OSNet engine: {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Unable to create OSNet execution context: {path}")
        # Engines built here expose float32 I/O even with FP16 internal layers.
        for name in ("images", "embeddings"):
            if self.engine.get_tensor_dtype(name) != trt.float32:
                raise RuntimeError(f"Unexpected OSNet tensor dtype: {name}")
        self.path = path

    @torch.inference_mode()
    def __call__(self, crops: list[np.ndarray]) -> torch.Tensor:
        if not crops or len(crops) > self.config.batch_size:
            raise ValueError(f"OSNet batch must contain 1..{self.config.batch_size} crops")
        with torch.cuda.stream(self.stream):
            images = torch.stack([self.preprocess(crop) for crop in crops]).to(self.device).contiguous()
            if not self.context.set_input_shape("images", tuple(images.shape)):
                raise RuntimeError(f"OSNet rejected input shape {tuple(images.shape)}")
            shape = tuple(self.context.get_tensor_shape("embeddings"))
            if len(shape) != 2 or shape[0] != len(crops) or any(dim <= 0 for dim in shape):
                raise RuntimeError(f"Invalid OSNet output shape: {shape}")
            output = torch.empty(shape, dtype=torch.float32, device=self.device)
            if not self.context.set_tensor_address("images", images.data_ptr()):
                raise RuntimeError("Unable to bind OSNet input")
            if not self.context.set_tensor_address("embeddings", output.data_ptr()):
                raise RuntimeError("Unable to bind OSNet output")
            if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                raise RuntimeError("OSNet TensorRT execution failed")
            # The blocking copy also keeps the CUDA input/output buffers alive until
            # TensorRT finishes on this dedicated CUDA stream.
            return output.cpu()


def _build_engine(config: ReidConfig, extractor, onnx_path: Path, target: Path):
    import tensorrt as trt

    sample = torch.zeros((1, 3, 256, 128), dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            extractor.model,
            sample,
            str(onnx_path),
            input_names=["images"],
            output_names=["embeddings"],
            dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    # Use TensorRT's native InstanceNormalization implementation, including
    # FP32 accumulation for OSNet-AIN's per-instance statistics.
    parser.set_flag(trt.OnnxParserFlag.NATIVE_INSTANCENORM)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"OSNet ONNX parsing failed:\n{errors}")
    settings = builder.create_builder_config()
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 * 1024)
    # Avoid an exhaustive tactic search on the same GPU serving live cameras.
    settings.builder_optimization_level = 1
    settings.max_aux_streams = 0
    if config.precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("This GPU does not support fast FP16; use REID_ENGINE_PRECISION=fp32")
        settings.set_flag(trt.BuilderFlag.FP16)
        settings.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for index in range(network.num_layers):
            layer = network.get_layer(index)
            if layer.type == trt.LayerType.NORMALIZATION:
                layer.precision = trt.float32
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "images", (1, 3, 256, 128),
        (min(4, config.batch_size), 3, 256, 128),
        (config.batch_size, 3, 256, 128),
    )
    settings.add_optimization_profile(profile)
    print("Building OSNet TensorRT engine (optimization level 1)...", flush=True)
    serialized = builder.build_serialized_network(network, settings)
    if serialized is None:
        raise RuntimeError("OSNet TensorRT engine build failed")
    target.write_bytes(bytes(serialized))


def _validate_engine(config: ReidConfig, reference, target: Path):
    """Reject nonfinite or inaccurate exports before publishing into the PVC."""
    engine = TensorRTExtractor(config, target)
    rng = np.random.default_rng(42)
    crops = [rng.integers(0, 256, (256, 128, 3), dtype=np.uint8)
             for _ in range(config.batch_size)]
    for size in sorted({1, min(2, config.batch_size), config.batch_size}):
        expected = torch.nn.functional.normalize(reference(crops[:size]).float(), dim=1)
        actual = torch.nn.functional.normalize(engine(crops[:size]).float(), dim=1)
        cosine = (expected * actual).sum(dim=1)
        if not torch.isfinite(actual).all() or not torch.all(cosine >= 0.995):
            raise RuntimeError(f"OSNet TensorRT accuracy check failed: batch={size}, cosine={cosine}")
        print(f"OSNet validated: batch={size}, min_cosine={cosine.min().item():.6f}", flush=True)


def prepare_reid(config: ReidConfig) -> None:
    if config.model_format == "engine" and not config.device.startswith("cuda"):
        raise RuntimeError("OSNet engine export requires CUDA; use REID_MODEL_FORMAT=pt on CPU")
    target = config.engine_path() if config.model_format == "engine" else None
    if target is not None and target.is_file():
        print(f"OSNet engine reused: {target}", flush=True)
        return
    root = Path(config.models_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(str(target) + ".lock") if target else root / f"{config.model_name}.weights.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target is not None and target.is_file():
            return
        # The downloaded checkpoint is shared across all GPU-specific engines.
        with (root / ".osnet-download.lock").open("w") as download_lock:
            fcntl.flock(download_lock, fcntl.LOCK_EX)
            extractor = _pytorch_extractor(config, "cpu")
        if target is None:
            return
        print(f"Exporting OSNet engine: {target}", flush=True)
        with tempfile.TemporaryDirectory(prefix=".osnet-export-", dir=root) as tmp:
            onnx_path = Path(tmp) / "osnet.onnx"
            engine_path = Path(tmp) / "osnet.engine"
            _build_engine(config, extractor, onnx_path, engine_path)
            _validate_engine(config, extractor, engine_path)
            engine_path.replace(target)
        print(f"OSNet engine ready: {target}", flush=True)


def create_reid(config: ReidConfig):
    if config.model_format == "engine":
        return TensorRTExtractor(config)
    return _pytorch_extractor(config, config.device)
