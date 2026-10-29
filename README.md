# Detector de pessoas

Serviço de detecção de pessoas e pose usando YOLO Pose com TensorRT (`.engine`) ou PyTorch (`.pt`), recebendo imagens pelo `is-wire-sea` e publicando anotações protobuf.

## Arquitetura

O deployment usa um pod dedicado por câmera. O `StatefulSet` associa cada ordinal a um ID de câmera e inicia uma instância independente do modelo.

Essa opção mantém o estado do tracker isolado, evita competição entre inferências paralelas na mesma GPU e permite reiniciar ou escalar uma câmera sem afetar as demais. Um único pod com várias câmeras só é indicado se for implementado batching real e houver restrição de memória GPU.

## Tópicos

- Entrada: `CameraGateway.<camera_id>.Frame`, mensagem `is_msgs.image_pb2.Image`.
- Detecção: `SkeletonDetector.<camera_id>.Detection`, mensagem `ObjectAnnotations`.
- Visualização: `SkeletonDetector.<camera_id>.Frame`, mensagem `Image` contendo JPEG anotado.

Cada `ObjectAnnotation` também pode conter `embedding`, um vetor `float` L2-normalizado gerado pelo `osnet_ain_x1_0` do Torchreid. O campo protobuf usa o número 6 e é aditivo, portanto consumidores antigos continuam compatíveis.

A entrada de câmera usa `StreamSubscription`, com prefetch 1 e fila de tamanho 1, descartando frames antigos quando a inferência está ocupada. A visualização desenha bounding boxes, confiança, IDs do tracker, keypoints e as conexões do esqueleto COCO-17. Ela é processada em uma thread separada e também é publicada com semântica de stream.

## Configuração

Variáveis principais:

- `CAMERA_ID`: câmera atendida pelo pod.
- `BROKER_URI`: URI recebida pelo Secret `rabbitmq-uri`; no cluster aponta para o Service `rabbitmq:5672`.
- `FRAME_TRACE_SAMPLE_RATIO`: amostragem raiz do Zipkin/OpenTelemetry; padrão `0.01` (1%).
- `STREAM_EXPIRATION_SECONDS`: expiração de frames e detecções latest-only; padrão `2.0`.
- `MODEL_VERSION` e `MODELS_DIR`: nome e diretório compartilhado do modelo.
- `MODEL_FORMAT`: formato usado na inferência; `engine` (padrão) ou `pt`.
  As formas `.engine` e `.pt` também são aceitas.
- `ENGINE_PRECISION`: precisão usada na exportação TensorRT; só se aplica a `engine`.
- O arquivo TensorRT recebe automaticamente um sufixo derivado do nome da GPU
  e do identificador exposto pelo container, por exemplo
  `yolo26x-pose.fp16.gpu-nvidia-geforce-rtx-4090-0.engine`. Isso evita reutilizar o
  mesmo engine entre GPUs com arquiteturas diferentes e torna a instância
  visível no tracing.
- `CONFIDENCE_THRESHOLD` e `IOU`: parâmetros da detecção.
- `TRACKER_ENABLED`: habilita tracking persistente.
- `VISUALIZATION_ENABLED`: habilita o tópico visual; padrão `1`.
- `VISUALIZATION_QUALITY`: qualidade JPEG de 0 a 100; padrão `80`.
- `VISUALIZATION_MAX_WIDTH`: largura máxima visual em pixels; padrão `854` (aproximadamente 480p em 16:9).

Para preservar a latência, mantenha a visualização desabilitada quando ela não for necessária. Quando habilitada, o custo adicional fica fora do caminho crítico, mas aumenta o uso de CPU, banda e publicação no broker.

### Seleção do formato

Altere somente `MODEL_FORMAT` no `compose.yaml` ou no ConfigMap do manifesto
Kubernetes:

```yaml
# TensorRT: baixa o .pt e exporta/reutiliza o engine da GPU
MODEL_FORMAT: "engine"

# PyTorch: baixa/reutiliza diretamente o checkpoint
MODEL_FORMAT: "pt"
```

Nos dois modos, `MODEL_URL` aponta para o checkpoint `.pt` de origem. O modo
`pt` usa `<MODELS_DIR>/<MODEL_VERSION>.pt`; o modo `engine` gera e usa o
arquivo com precisão e GPU no nome.

## Execução local

```bash
MODEL_FORMAT=pt python src/main.py --mode verify-model
MODEL_FORMAT=pt VISUALIZATION_ENABLED=1 python src/main.py --mode inference
```

Para iniciar quatro containers locais, um por câmera, todos usando a GPU
física `1` e publicando frames anotados:

```bash
docker compose up -d
docker compose logs -f
```

O `compose.yaml` usa o mesmo volume `./models` para reutilizar o `.pt` e os
engines. Selecione o formato em `x-detector-environment.MODEL_FORMAT`. A
GPU física `1` aparece como `cuda:0` dentro de cada container, porque é a única
GPU exposta ao processo.

A imagem Docker prepara o artefato selecionado e então entra em inferência.
No modo `pt`, a preparação apenas baixa o checkpoint caso ele ainda não exista.
No modo `engine`, ela exporta o TensorRT quando necessário. Monte um volume
persistente em `/app/models` para reutilizar ambos.

## Kubernetes

O manifesto `k8s/is-person-detector-multicamera.yaml` cria nove réplicas, uma para cada câmera listada no ConfigMap. O ordinal do pod seleciona a linha correspondente em `camera_ids`.

No Kubernetes, o init container executa `verify-model` com o PVC montado em
`/app/models`. O container `detector` sobrescreve o comando padrão da imagem e
entra diretamente em `inference`. O valor do ConfigMap é repassado aos dois
containers: com `pt`, o init container garante o checkpoint; com `engine`, ele
garante o TensorRT correspondente à GPU. Em um restart, o arquivo persistido no
PVC é reutilizado.

O checkpoint `.pt` geralmente exige mais memória de GPU e RAM que o engine
TensorRT. Ao trocar para `pt`, ajuste `resources.requests` e `resources.limits`
de acordo com o modelo e a GPU disponíveis.

O init container também baixa os pesos do `osnet_ain_x1_0` para `/app/models/torch` no PVC. O cluster precisa permitir essa saída na primeira inicialização; em ambiente sem internet, preencha o cache ou configure `REID_MODEL_PATH` com um checkpoint local.

Para publicar a imagem usada pelo manifesto:

```bash
docker buildx build --platform linux/amd64 -f Dockerfile.engine \
  -t 10.10.50.125:5000/is-person-detector:2.1.2-osnet-embedding --push .
```

Depois aplique o deployment:

```bash
kubectl apply -f k8s/is-person-detector-multicamera.yaml
```

### Regra entre câmeras e réplicas

O número de `replicas` do `StatefulSet` deve ser exatamente igual ao número de câmeras listadas em `camera_ids`. O mapeamento é feito pelo ordinal do pod:

```text
is-person-detector-0 -> primeira câmera
is-person-detector-1 -> segunda câmera
is-person-detector-2 -> terceira câmera
```

Se houver mais réplicas que câmeras, o pod ficará sem ID e falhará com:

```text
camera_id not found for pod ordinal N
```

Ao remover câmeras, ajuste os dois valores antes de aplicar:

```yaml
# camera_ids possui 7 linhas
replicas: 7
```

Depois execute:

```bash
docker build -t miguelgrigorio27/is-person-detector:2.0.0 .
docker push miguelgrigorio27/is-person-detector:2.0.0
kubectl apply -f k8s/is-person-detector-multicamera.yaml
kubectl rollout status statefulset/is-person-detector
```

Validações úteis:

```bash
kubectl apply --dry-run=client -f k8s/is-person-detector-multicamera.yaml
kubectl get pods -l app=is-person-detector
kubectl logs statefulset/is-person-detector -c detector
```

## Latência e operação

O serviço descarta frames antigos na entrada quando há acúmulo, reutiliza conexões UDP e mantém a publicação assíncrona. A fila de detecções também é limitada para impedir crescimento ilimitado de memória. O modelo é aquecido na inicialização; esse custo ocorre somente durante o startup.

O stream exige que o produtor de imagens também publique frames com `publish_stream`. O detector usa um grupo estável por câmera (`person-detector-<camera_id>`); não reutilize esse grupo para outro estágio que precise receber uma cópia independente dos frames.

Ao investigar desempenho, compare separadamente decode da imagem, inferência TensorRT ou PyTorch, serialização protobuf e publicação. A visualização deve ser avaliada por CPU, tráfego e taxa de descarte visual, sem ser usada como medida direta da latência da detecção.

## Recuperação de falhas

Os workers de publicação de detecções e visualização recriam a conexão com o broker quando ocorre uma falha, usando backoff de até 30 segundos. As filas são limitadas para evitar crescimento de memória.

O processo mantém marcadores separados: startup após modelo/broker inicializados, liveness enquanto o loop principal progride e readiness somente depois de um frame válido inferido recentemente. Assim, câmera sem frames deixa o pod `NotReady` sem confundir indisponibilidade da fonte com travamento do processo.

Detecções e frames anotados usam `publish_stream()` com expiração curta e fila local de um item. `ObjectAnnotations.frame_id` recebe a sequência da imagem original; o frame anotado preserva `header`, `sequence` e `timestamp_source`. O tracing usa somente OpenTelemetry/Zipkin v2, com propagação B3 feita pelo `is-wire-sea`; o Commtrace UDP legado não é utilizado.
