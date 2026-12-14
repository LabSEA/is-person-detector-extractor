# Rollout do detector em odin

Na conferência para este rollout, o StatefulSet
`default/is-person-detector` estava na revisão 20 com zero réplicas e a
imagem `2.3.0-latest-frame` fixada por digest. O PVC local
`yolo-models-pvc` estava vinculado e RabbitMQ e Zipkin tinham um endpoint
pronto cada. O nó `odin` é o único com GPU elegível. A candidata herda o
runtime CUDA e TensorRT da imagem instalada, preserva a recepção
assíncrona e o OSNet TensorRT e atualiza as dependências de mensagens
e transporte.

## 1. Conferência antes da janela de implantação

Execute da raiz do repositório. Mantenha a sessão e o diretório temporário
até encerrar a janela de implantação.

```bash
context="$(kubectl config current-context)"
k() { kubectl --context "$context" -n default "$@"; }
rollout_dir="$(mktemp -d)"

kubectl config get-contexts "$context"
k get node odin -L gpu,kubernetes.io/hostname
k get pvc yolo-models-pvc
k get pv yolo-models-pv
k get svc rabbitmq zipkin
k get endpointslice -l kubernetes.io/service-name=rabbitmq
k get endpointslice -l kubernetes.io/service-name=zipkin
k get statefulset is-person-detector
k rollout history statefulset/is-person-detector

baseline_replicas="$(k get statefulset is-person-detector -o jsonpath='{.spec.replicas}')"
baseline_start="$(k get statefulset is-person-detector -o jsonpath='{.spec.ordinals.start}')"
baseline_controller_revision="$(k get statefulset is-person-detector -o jsonpath='{.status.currentRevision}')"
baseline_revision="$(k get controllerrevision "$baseline_controller_revision" -o jsonpath='{.revision}')"
k get statefulset is-person-detector -o yaml > "$rollout_dir/baseline-statefulset.yaml"
k get configmap is-person-detector-config -o yaml > "$rollout_dir/baseline-configmap.yaml"
printf '%s\n' "$baseline_replicas" > "$rollout_dir/baseline-replicas"
printf '%s\n' "${baseline_start:-0}" > "$rollout_dir/baseline-ordinal"
printf '%s\n' "$baseline_revision" > "$rollout_dir/baseline-revision"
```

Confirme o PVC em `Bound`, o nó em `Ready` e endpoints prontos do broker e
do Zipkin. Confira o estado do StatefulSet antes de executar o canário. Este
plano parte de zero réplicas. Se o serviço já estiver recebendo tráfego, use
a quantidade ativa como linha de base e combine uma janela antes de reduzir
as réplicas. O rollout reaproveita o PVC existente.

## 2. Construção e publicação

O Docker da máquina de build precisa acessar o registry interno usado pelo
cluster. O build usa a imagem instalada por digest em `Dockerfile.odin`.

```bash
image=10.10.50.125:5000/is-person-detector
release="2.3.1-odin-$(date -u +%Y%m%dT%H%M%SZ)"
docker build --platform linux/amd64 -f Dockerfile.odin -t "$image:$release" .
docker push "$image:$release"

digest="$(curl -fsSI \
  -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json' \
  "http://10.10.50.125:5000/v2/is-person-detector/manifests/$release" |
  awk 'tolower($1) == "docker-content-digest:" { sub(/\r$/, "", $2); print $2 }')"
printf '%s\n' "$digest" | grep -Ex 'sha256:[0-9a-f]{64}'
printf '%s\n' "$image:$release@$digest" > "$rollout_dir/candidate-image"
```

Use nas duas etapas seguintes o digest confirmado pelo registry. A
renderização substitui a tag do manifesto pela tag publicada com seu
digest. A mesma imagem serve ao init container e ao detector.

## 3. Validação com uma câmera

O ordinal `0` corresponde à câmera `1` no ConfigMap atual. Confirme que essa
câmera está publicando frames e mantenha a visualização desabilitada durante
o canário, como no manifesto multicâmera. O manifesto declara
`spec.ordinals.start: 0` para que o mapeamento funcione em clusters com
um ordinal inicial diferente de uma implantação anterior.

```bash
cp k8s/is-person-detector-multicamera.yaml "$rollout_dir/"
render_odin() {
  cat > "$rollout_dir/kustomization.yaml" <<EOF
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - is-person-detector-multicamera.yaml
images:
  - name: $image
    newTag: $release
    digest: $digest
replicas:
  - name: is-person-detector
    count: $1
EOF
  kubectl kustomize "$rollout_dir"
}

render_odin 1 > "$rollout_dir/one-camera.yaml"
k apply --dry-run=server -f "$rollout_dir/one-camera.yaml"
k diff -f "$rollout_dir/one-camera.yaml"
```

O `kubectl diff` retorna 1 quando encontra alterações. Confira o digest, o
PVC existente, o seletor de `odin` e a réplica única antes de aplicar.

```bash
k apply -f "$rollout_dir/one-camera.yaml"
k rollout status statefulset/is-person-detector --timeout=15m
k get pod is-person-detector-0 -o wide
k logs is-person-detector-0 -c prepare-model
k logs is-person-detector-0 -c detector --tail=100
k exec is-person-detector-0 -c detector -- stat -c '%y' /tmp/detector.last-frame
```

- Confira a preparação ou reutilização de YOLO e OSNet, a assinatura no
  RabbitMQ e a atualização do horário de `/tmp/detector.last-frame`.
  A prontidão por si só confirma a conexão de entrada e a atividade
  do processo.
- De um terminal com `BROKER_URI` configurado para o RabbitMQ do cluster,
  execute `python tools/check_embeddings.py --camera 1 --dimension 512 --timeout 60`
  enquanto houver pessoas no quadro. O verificador usa um grupo próprio.
  Se o produtor usar o relógio da câmera, acrescente
  `--require-camera-timestamp`.
- Em outro terminal, use `kubectl --context "$context" -n default port-forward
  svc/zipkin 19411:9411`. Em `http://127.0.0.1:19411`, selecione o serviço
  da câmera 1, `Skeleton.1.Detector`. Verifique um span `frame_pipeline`
  com os atributos `frame.sequence`, `frame.input_wait_ms`,
  `model.inference_ms` e `detection.embedding_ms`, e um
  `detection_publish` filho com `messaging.queue_wait_ms`.
  A amostragem raiz é 1% e segue a decisão do pai quando há B3 de entrada.
- Use os bindings oficiais do `is-msgs-sea 1.4.0` para comparar
  `ObjectAnnotations.image_sequence` e `header` com a sequência e o
  header do frame de entrada. Confirme a correspondência também em uma
  detecção com zero pessoas. A origem do horário está em
  `Message.metadata["timestamp_source"]`, e o `created_at` da detecção
  marca a montagem do envelope.

## 4. Expansão

Avance para três câmeras após o canário. Acompanhe erros, reinícios,
publicação e consumo de GPU e memória antes de chegar a nove. Os três
primeiros ordinais correspondem às câmeras 1, 2 e 3.

```bash
render_odin 3 > "$rollout_dir/three-cameras.yaml"
k apply -f "$rollout_dir/three-cameras.yaml"
k rollout status statefulset/is-person-detector --timeout=15m
k get pods -l app=is-person-detector -o wide
```

```bash
render_odin 9 > "$rollout_dir/nine-cameras.yaml"
k apply -f "$rollout_dir/nine-cameras.yaml"
k rollout status statefulset/is-person-detector --timeout=20m
k get pods -l app=is-person-detector -o wide
```

Confirme que todos os pods estão em `odin`. Para cada câmera com fonte
ativa, confira o marcador de frame recente e ao menos uma detecção no
tópico `SkeletonDetector.<camera_id>.Detection`. Em caso de falha,
consulte primeiro os eventos do pod, os logs do init container e os logs
do detector.

O manifesto opcional da câmera 100 usa o mesmo PVC e o mesmo nó. Quando
precisar ativá-lo, renderize esse arquivo com o digest aprovado e valide
sua réplica como um canário próprio.

## 5. Reversão

Se a candidata falhar, recupere a revisão, o ordinal inicial e o número
de réplicas anotados na etapa 1. Na conferência inicial havia zero réplicas.

```bash
baseline_replicas="$(cat "$rollout_dir/baseline-replicas")"
baseline_start="$(cat "$rollout_dir/baseline-ordinal")"
baseline_revision="$(cat "$rollout_dir/baseline-revision")"
k rollout undo statefulset/is-person-detector --to-revision="$baseline_revision"
k patch statefulset is-person-detector --type=merge --patch \
  "$(printf '{"spec":{"ordinals":{"start":%s},"replicas":%s}}' "$baseline_start" "$baseline_replicas")"
k rollout status statefulset/is-person-detector --timeout=15m
k get pods -l app=is-person-detector -o wide
```

A reversão reaproveita o PVC. Se o `OrderedReady` ficar aguardando um pod
candidato `NotReady`, confirme primeiro que o template do StatefulSet
voltou ao digest anterior. Recrie apenas o pod que estiver bloqueando a
transição e confira a revisão antes de avançar ao seguinte.
