"""Generate a local is_msgs package with an additive embedding field."""
from pathlib import Path
import importlib.util
import shutil
import subprocess
import sys
import tempfile

source = Path(importlib.util.find_spec("is_msgs").submodule_search_locations[0])
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/app/is_msgs")
output.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as tmp_name:
    tmp = Path(tmp_name)
    proto_root = tmp / "proto"
    proto_pkg = proto_root / "is_msgs"
    proto_pkg.mkdir(parents=True)
    for name in ("image.proto", "common.proto", "validate.proto"):
        shutil.copy2(source / name, proto_pkg / name)

    image = proto_pkg / "image.proto"
    text = image.read_text()
    marker = "  repeated PointAnnotation keypoints = 5;"
    addition = marker + "\n\n  // L2-normalized person re-identification feature vector.\n  repeated float embedding = 6 [packed = true];"
    if marker not in text:
        raise RuntimeError("ObjectAnnotation keypoints field not found")
    image.write_text(text.replace(marker, addition, 1))

    import grpc_tools
    include = Path(grpc_tools.__file__).parent / "_proto"
    subprocess.run([
        sys.executable, "-m", "grpc_tools.protoc",
        f"--proto_path={proto_root}",
        f"--proto_path={include}",
        f"--python_out={tmp}",
        str(proto_pkg / "validate.proto"),
        str(proto_pkg / "common.proto"),
        str(proto_pkg / "image.proto"),
    ], check=True)
    generated = tmp / "is_msgs"
    for name in ("__init__.py", "validate_pb2.py", "common_pb2.py", "image_pb2.py"):
        target = output / name
        if name == "__init__.py":
            target.write_text("")
        else:
            shutil.copy2(generated / name, target)
