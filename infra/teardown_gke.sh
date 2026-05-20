#!/bin/bash
set -e
source .env

echo "=== DELETING GKE CLUSTER (stops $0.10/hr charge) ==="
read -p "Are you sure? This deletes the cluster. Your data is safe in GCS. (y/N): " confirm
if [ "$confirm" = "y" ]; then
  gcloud container clusters delete medical-coding-cluster \
    --region=$GCP_REGION \
    --quiet
  echo "=== Cluster deleted. GCS data is intact ==="
else
  echo "Cancelled"
fi