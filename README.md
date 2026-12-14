# Detector de pessoas

Serviço de detecção de pessoas e pose usando YOLO Pose com TensorRT (`.engine`) ou PyTorch (`.pt`), recebendo imagens pelo `is-wire-sea` e publicando anotações protobuf.

## Arquitetura

O deployment usa um pod dedicado por câmera. O `StatefulSet` associa cada ordinal a um ID de câmera e inicia uma instância independente do modelo.

Essa opção mantém o estado do tracker isolado, evita competição entre inferências paralelas na mesma GPU e permite reiniciar ou escalar uma câmera sem afetar as demais. Um único pod com várias câmeras só é indicado se for implementado batching real e houver restrição de memória GPU.

## Tópicos

- Entrada: `CameraGateway.<camera_id>.Frame`, mensagem `is_msgs.image_pb2.Image`.
- Detecção: `SkeletonDetector.<camera_id>.Detection`, mensagem `ObjectAnnotations`.
- Visualização: `SkeletonDetector.<camera_id>.Frame`, mensagem `Image` contendo JPEG anotado.

Cada `ObjectAnnotation` também pode conter `embedding`, um vetor `float` L2-normalizado gerado pelo `osnet_ain_x1_0` do Torchreid. O campo protobuf usa o número 6 no `is-msgs-sea 1.4.0`. O transporte usa `is-wire-sea 3.1.0`.

A entrada de câmera usa `StreamSubscription`, com prefetch 1 e fila de tamanho 1, descartando frames antigos quando a inferência está ocupada. A visualização desenha bounding boxes, confiança, IDs do tracker, keypoints e as conexões do esqueleto COCO-17. Ela é processada em uma thread separada e também é publicada com semântica de stream.

## Configuração

Variáveis principais:

- `CAMERA_ID`: câmera atendida pelo pod.
- `BROKER_URI`: URI recebida pelo Secret `rabbitmq-uri`; no cluster aponta para o Service `rabbitmq:5672`.
- `FRAME_TRACE_SAMPLE_RATIO`: amostragem raiz do Zipkin/OpenTelemetry; padrão `0.01` (1%).
- `STREAM_EXPIRATION_SECONDS`: expiração de frames e detecções latest-only; padrão `2.0`.
- `MODEL_VERSION` e `MODELS_DIR`: nome e diretório compartilhado do modelo.
- `MODEL_SHA256` confere a integridade do checkpoint `.pt`. Atualize o valor ao trocar `MODEL_URL` ou use um valor vazio para um checkpoint sem digest publicado.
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
- `REID_MODEL_FORMAT` seleciona `engine` ou `pt` para o OSNet. O padrão segue `MODEL_FORMAT`. O Compose usa PyTorch para o OSNet e os manifestos de `odin` usam TensorRT FP16.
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

O download é validado em um diretório temporário do mesmo volume antes de
entrar no cache. O Compose e o ConfigMap usam o SHA-256 publicado para o
checkpoint padrão. Ao trocar de checkpoint, use um novo `MODEL_VERSION`
para gerar engines com a versão correspondente. [Release do Ultralytics](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0)

## Execução local

```bash
MODEL_FORMAT=pt python src/main.py --mode verify-model
MODEL_FORMAT=pt VISUALIZATION_ENABLED=1 python src/main.py --mode inference
```

Para iniciar quatro containers locais, um por câmera, todos usando a GPU
física `1` e publicando frames anotados:

```bash
docker build -t is-person-detector:local .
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

Os manifestos usam o PVC local `yolo-models-pvc` e fixam os pods no nó
`odin`, onde o volume `hostPath` reside. A instalação existente já tem o
volume vinculado. Um rollout para vários nós requer armazenamento
compartilhado antes da migração.

O checkpoint `.pt` geralmente exige mais memória de GPU e RAM que o engine
TensorRT. Ao trocar para `pt`, ajuste `resources.requests` e `resources.limits`
de acordo com o modelo e a GPU disponíveis.

O init container prepara o OSNet no mesmo PVC. Na primeira exportação
TensorRT, ele baixa os pesos para `/app/models/torch`. Em ambiente sem acesso
externo, preencha o cache ou configure `REID_MODEL_PATH` com um checkpoint local.

O [plano de rollout em odin](k8s/rollout-odin.md) cobre a publicação da
imagem, a validação com uma câmera, a expansão para nove e o rollback.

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

Depois reaplique o manifesto multicâmera e acompanhe o rollout.

Validações úteis:

```bash
kubectl apply --dry-run=client -f k8s/is-person-detector-multicamera.yaml
kubectl get pods -l app=is-person-detector
kubectl logs statefulset/is-person-detector -c detector
```

## Latência e operação

Uma thread recebe e confirma continuamente os frames no RabbitMQ. Ela guarda
apenas o frame pendente mais recente para a inferência. A publicação de
detecções e o JPEG de visualização usam threads e filas próprias de um item.
O modelo é aquecido na inicialização.

O stream exige que o produtor de imagens também publique frames com `publish_stream`. O detector usa um grupo estável por câmera (`person-detector-<camera_id>`); não reutilize esse grupo para outro estágio que precise receber uma cópia independente dos frames.

Ao investigar desempenho, compare separadamente decode da imagem, inferência TensorRT ou PyTorch, serialização protobuf e publicação. A visualização deve ser avaliada por CPU, tráfego e taxa de descarte visual, sem ser usada como medida direta da latência da detecção.

## Recuperação de falhas

Os workers de publicação de detecções e visualização recriam a conexão com o broker quando ocorre uma falha, usando backoff de até 30 segundos. As filas são limitadas para evitar crescimento de memória.

No Kubernetes, a prontidão exige o aquecimento inicial do modelo, a assinatura no RabbitMQ e um loop de consumo ativo. A implantação avança mesmo com câmeras sem frames. O arquivo `/tmp/detector.last-frame` registra o último frame processado para diagnosticar a disponibilidade da câmera. O caminho pode ser definido com `LAST_FRAME_PATH`.

Detecções e frames anotados usam `publish_stream()` com expiração curta e fila local de um item. O frame anotado preserva `header`, `sequence` e `timestamp_source`. O tracing usa OpenTelemetry/Zipkin v2 com propagação B3 feita pelo `is-wire-sea`.

### Spans e horários

- `frame_pipeline` começa quando o loop de inferência retira um frame do
  buffer local. O contexto B3 de entrada vira o pai quando presente.
  `frame.input_wait_ms` mede a espera anterior ao span. O span registra
  descartes no buffer, decode, inferência YOLO, extração ReID e empacotamento.
- `detection_publish` é filho de `frame_pipeline` e mede a chamada de
  publicação ao RabbitMQ. `messaging.queue_wait_ms` é calculado desde a
  criação do envelope, incluindo o fim do empacotamento e a espera até o
  worker publicar.
- O exportador envia em lote para `/api/v2/spans`. Por padrão, amostra 1%
  dos traces iniciados no detector e segue a decisão de amostragem do pai
  para traces recebidos. O frame visual preserva os metadados de origem,
  com um envelope próprio.
- A detecção usa o `ObjectAnnotations` oficial de `is-msgs-sea 1.4.0`.
  Leia `header.stamp` para sincronizar as detecções e use
  `image_sequence` junto com `header.frame_id` para identificar o frame.
  O detector copia o header inteiro, inclusive os nanossegundos, e a
  sequência mesmo quando a detecção tem zero pessoas. O `frame_id` numérico
  legado continua levando a sequência quando cabe num `int64`.
- O metadado AMQP `timestamp_source` preserva a origem indicada por
  `Image.timestamp_source`. Os valores são câmera (1), recebimento pelo
  gateway (2) e origem não especificada (0).
- O envelope AMQP leva o `created_at` do detector, em milissegundos Unix
  no transporte, registrado após a inferência e antes de empacotar a detecção.

## Validação de embeddings

Com o broker e o detector em execução, valide a primeira detecção com pessoas.
O comando retorna sucesso quando todos os vetores têm a dimensão esperada e
norma L2 unitária. Para outro modelo ReID, ajuste `--dimension`.
Use `--require-camera-timestamp` quando o produtor disponibilizar o
horário da câmera. A opção exige um `header.stamp` presente e o metadado
AMQP `timestamp_source` igual a `TIMESTAMP_SOURCE_CAMERA`.

```bash
python tools/check_embeddings.py --camera 1 --dimension 512 --timeout 30
```
