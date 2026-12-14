#!/usr/bin/env python3
"""Valida os embeddings da primeira detecção que contém pessoas."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

from is_wire.core import Channel, StreamSubscription, Message
from is_msgs.image_pb2 import ObjectAnnotations, TIMESTAMP_SOURCE_CAMERA


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--broker", default=os.getenv("BROKER_URI", "amqp://guest:guest@localhost:5672"))
    parser.add_argument("--camera", default=os.getenv("CAMERA_ID", "1"))
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--dimension", type=int, default=512, help="Dimensão esperada (padrão do OSNet: 512)")
    parser.add_argument("--require-camera-timestamp", action="store_true",
                        help="Exige um timestamp marcado como fornecido pela câmera")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout deve ser positivo e finito")
    if args.dimension <= 0:
        parser.error("--dimension deve ser positiva")

    topic = f"SkeletonDetector.{args.camera}.Detection"
    group = f"check-embedding-{os.getpid()}"
    channel = Channel(uri=args.broker)
    stream = StreamSubscription(channel, group=group)
    stream.subscribe(topic)

    print(f"Aguardando mensagem em {topic}")
    deadline = time.monotonic() + args.timeout
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                msg = stream.consume(timeout=min(1.0, remaining))
            except (TimeoutError, OSError):
                continue
            if not isinstance(msg, Message):
                continue

            try:
                annotations = msg.unpack(ObjectAnnotations)
            finally:
                msg.ack()

            if not annotations.objects:
                continue

            image_sequence = annotations.image_sequence if annotations.HasField("image_sequence") else "ausente"
            print(f"image_sequence={image_sequence} frame_id={annotations.frame_id} objetos={len(annotations.objects)}")
            valid = True
            has_stamp = annotations.header.HasField("stamp")
            timestamp_source = msg.metadata.get("timestamp_source")
            if has_stamp:
                stamp = annotations.header.stamp
                print(f"  frame_stamp={stamp.seconds}.{stamp.nanos:09d} timestamp_source={timestamp_source}")
            if args.require_camera_timestamp and (
                not has_stamp or timestamp_source != TIMESTAMP_SOURCE_CAMERA
            ):
                print("Detecção sem timestamp fornecido pela câmera", file=sys.stderr)
                valid = False

            for index, obj in enumerate(annotations.objects):
                dimension = len(obj.embedding)
                norm = math.hypot(*obj.embedding)
                if dimension != args.dimension or not math.isclose(norm, 1.0, rel_tol=0, abs_tol=1e-3):
                    print(
                        f"  objeto[{index}] id={obj.id}: embedding inválido "
                        f"(dimensão={dimension}, esperada={args.dimension}, norma L2={norm:.6g})",
                        file=sys.stderr,
                    )
                    valid = False
            if valid:
                print(f"Embeddings válidos: dimensão {args.dimension} e norma L2 unitária")
                return 0
            return 1
    finally:
        stream.stop()
        channel.close()

    print(f"Nenhuma detecção com pessoas recebida em {args.timeout:g}s", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
