#!/usr/bin/env bash
# Spin up a local Kubernetes cluster and deploy the API into it.
#
#   ./scripts/kind-up.sh            # create cluster + build image + deploy
#   ./scripts/kind-up.sh --delete   # tear everything down
#
# Requires: docker, kind, kubectl. None of these are installed in the sandbox
# this repo was developed in, so this script is NOT verified there — see
# docs/VERIFICATION.md, which marks it NOT RUN HERE.

set -euo pipefail

CLUSTER="${CLUSTER:-churn}"
IMAGE="${IMAGE:-ghcr.io/emmanuelmassawe/bank-churn-api:dev}"
NAMESPACE="churn"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required tool: $1" >&2
    exit 1
  }
}

if [[ "${1:-}" == "--delete" ]]; then
  need kind
  kind delete cluster --name "$CLUSTER"
  echo "deleted cluster $CLUSTER"
  exit 0
fi

need docker
need kind
need kubectl

echo "== 1. cluster"
if kind get clusters | grep -qx "$CLUSTER"; then
  echo "cluster $CLUSTER already exists"
else
  kind create cluster --name "$CLUSTER" --config - <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraPortMappings:
      - containerPort: 30080
        hostPort: 8080
        protocol: TCP
YAML
fi

echo "== 2. image"
docker build -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

echo "== 3. namespace + secret"
kubectl get namespace "$NAMESPACE" >/dev/null 2>&1 || kubectl create namespace "$NAMESPACE"

# Secrets are generated locally and never committed. Override by exporting them.
if ! kubectl -n "$NAMESPACE" get secret churn-secrets >/dev/null 2>&1; then
  kubectl -n "$NAMESPACE" create secret generic churn-secrets \
    --from-literal=MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://mlflow:5000}" \
    --from-literal=ADMIN_TOKEN="${ADMIN_TOKEN:-$(openssl rand -hex 32)}" \
    --from-literal=MLFLOW_TRACKING_USERNAME="${MLFLOW_TRACKING_USERNAME:-}" \
    --from-literal=MLFLOW_TRACKING_PASSWORD="${MLFLOW_TRACKING_PASSWORD:-}"
  echo "created churn-secrets"
fi

echo "== 4. apply overlay"
kubectl apply -k k8s/overlays/dev

echo "== 5. wait for readiness"
kubectl -n "$NAMESPACE" rollout status deployment/churn-api --timeout=180s

echo "== 6. smoke test"
kubectl -n "$NAMESPACE" port-forward svc/churn-api 8000:80 >/dev/null 2>&1 &
PF_PID=$!
trap 'kill $PF_PID 2>/dev/null || true' EXIT
sleep 4
for probe in /healthz /readyz /metrics; do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8000$probe" || echo 000)
  echo "  $probe -> $code"
done

echo
echo "cluster $CLUSTER is up. Inspect with:"
echo "  kubectl -n $NAMESPACE get pods,svc,cronjobs"
echo "  kubectl -n $NAMESPACE logs deploy/churn-api"
