#!/bin/bash
set -e
source .env

SA_EMAIL="medical-coding-trainer@${GCP_PROJECT}.iam.gserviceaccount.com"
KSA_NAME="medical-coding-ksa"
NAMESPACE="default"

echo "=== Creating Kubernetes service account ==="
kubectl create serviceaccount $KSA_NAME --namespace=$NAMESPACE || echo "KSA already exists"

echo "=== Binding KSA to GSA ==="
gcloud iam service-accounts add-iam-policy-binding $SA_EMAIL \
  --role roles/iam.workloadIdentityUser \
  --member "serviceAccount:${GCP_PROJECT}.svc.id.goog[${NAMESPACE}/${KSA_NAME}]"

kubectl annotate serviceaccount $KSA_NAME \
  --namespace=$NAMESPACE \
  iam.gke.io/gcp-service-account=$SA_EMAIL \
  --overwrite

echo "=== Workload Identity configured. No key files needed ==="