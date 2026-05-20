#!/bin/bash
set -e
source .env

echo "=== Creating GKE cluster ==="
gcloud container clusters create medical-coding-cluster \
  --region=$GCP_REGION \
  --num-nodes=1 \
  --machine-type=e2-standard-4 \
  --no-enable-autoupgrade

echo "=== Adding GPU node pool ==="
gcloud container node-pools create gpu-training-pool \
  --cluster=medical-coding-cluster \
  --region=$GCP_REGION \
  --num-nodes=1 \
  --machine-type=g2-standard-24 \
  --accelerator=type=nvidia-l4,count=1,gpu-driver-version=latest \
  --disk-size=200GB \
  --disk-type=pd-ssd \
  --enable-autoscaling \
  --min-nodes=0 \
  --max-nodes=2 \
  --node-taints=nvidia.com/gpu=present:NoSchedule

echo "=== Connecting kubectl ==="
gcloud container clusters get-credentials medical-coding-cluster --region=$GCP_REGION

echo "=== Installing NVIDIA device plugin ==="
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.0/nvidia-device-plugin.yml

echo "=== GKE ready. Remember to run teardown_gke.sh when done training ==="