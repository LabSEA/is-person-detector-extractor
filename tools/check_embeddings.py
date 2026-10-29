#!/usr/bin/env python3
"""Lê uma detecção e verifica se cada ObjectAnnotation possui embedding."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Permite executar diretamente a partir da raiz do repositório.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from is_wire.core import Channel, StreamSubscription, Message
from is_msgs.image_pb2 import ObjectAnnotations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--broker", default=os.getenv("BROKER_URI", "amqp://guest:guest@localhost:5672"))
    parser.add_argument("--camera", default=os.getenv("CAMERA_ID", "1"))
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    topic = f"SkeletonDetector.{args.camera}.Detection"
    group = f"check-embedding-{os.getpid()}"
    channel = Channel(uri=args.broker)
    stream = StreamSubscription(channel, group=group)
    stream.subscribe(topic)

    print(f"Aguardando mensagem em {topic}")
    deadline = time.monotonic() + args.timeout
    try:
        while time.monotonic() < deadline:
            try:
                msg = stream.consume(timeout=1.0)
            except (TimeoutError, OSError):
                continue
            if not isinstance(msg, Message):
                continue

            try:
                annotations = msg.unpack(ObjectAnnotations)
                print(f"frame_id={annotations.frame_id} objetos={len(annotations.objects)}")
                for index, obj in enumerate(annotations.objects):
                    values = list(obj.embedding)
                    preview = values[:5]
                    print(
                        f"  objeto[{index}] id={obj.id} "
                        f"embedding_dim={len(values)} preview={preview}"
                    )
                msg.ack()
                return 0
            except Exception:
                msg.ack()
                raise
    finally:
        stream.stop()
        channel.close()

    print(f"Nenhuma mensagem recebida em {args.timeout:.1f}s")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
