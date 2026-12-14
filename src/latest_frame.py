"""Consume continuously while inference takes only the latest pending frame."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from threading import Condition, Event
import socket
import time

from is_wire.core import Channel, Message, StreamSubscription


@dataclass(frozen=True)
class ReceivedFrame:
    message: Message
    received_at: float
    received_total: int
    replaced_total: int


class LatestFrameBuffer:
    """One compressed frame in memory, replaced atomically on every arrival."""

    def __init__(self):
        self._condition = Condition()
        self._pending = None
        self._closed = False
        self._received = 0
        self._replaced = 0

    def put(self, message: Message, received_at: float) -> None:
        with self._condition:
            if self._closed:
                return
            self._received += 1
            if self._pending is not None:
                self._replaced += 1
            self._pending = ReceivedFrame(
                message, received_at, self._received, self._replaced,
            )
            self._condition.notify()

    def get(self, timeout: float = 0.1) -> ReceivedFrame | None:
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._pending is not None or self._closed, timeout,
            ):
                raise Empty()
            frame = self._pending
            self._pending = None
            return frame

    def discard_pending(self) -> None:
        with self._condition:
            self._pending = None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()


class LatestFrameReceiver:
    """Keep all input AMQP operations on one thread, independent of CUDA."""

    def __init__(self, broker_uri: str, camera_id: str, log, *, group: str | None = None):
        self._broker_uri = broker_uri
        self._camera_id = camera_id
        self._topic = f"CameraGateway.{camera_id}.Frame"
        self._group = group or f"person-detector-{camera_id}"
        self._log = log
        self._stop = Event()
        self.ready = Event()
        self.buffer = LatestFrameBuffer()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-input")
        self.future = self._worker.submit(self._run)

    def stop(self) -> None:
        # Do not close a socket or send AMQP commands from the inference thread.
        self._stop.set()
        self.buffer.close()

    def close(self) -> None:
        self.stop()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _run(self) -> None:
        backoff = 1.0
        try:
            while not self._stop.is_set():
                channel = None
                stream = None
                try:
                    # Reconnection is managed here so shutdown can interrupt
                    # backoff and no other thread needs to access the socket.
                    channel = Channel(
                        uri=self._broker_uri, reconnect=False,
                        connect_timeout=5.0, read_timeout=5.0, write_timeout=5.0,
                    )
                    stream = StreamSubscription(channel, group=self._group)
                    stream.subscribe(self._topic)
                    self.ready.set()
                    self._log.info("Consumo contínuo conectado: {}", self._topic)
                    backoff = 1.0
                    while not self._stop.is_set():
                        try:
                            message = stream.consume(timeout=0.1)
                        except (socket.timeout, TimeoutError):
                            continue
                        if not isinstance(message, Message):
                            continue
                        received_at = time.perf_counter()
                        # ACK every arrival here, including frames superseded
                        # before inference; never pass live ACKs across threads.
                        message.ack()
                        self.buffer.put(message, received_at)
                except Exception as exc:
                    if not self._stop.is_set():
                        self._log.warn(
                            "Recepção da câmera {} falhou: {}; reconectando em {}s",
                            self._camera_id, exc, backoff,
                        )
                finally:
                    self.ready.clear()
                    self.buffer.discard_pending()
                    if stream is not None:
                        stream.stop()
                    if channel is not None:
                        channel.close()
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2.0, 30.0)
        finally:
            self.ready.clear()
            self.buffer.close()
