#!/bin/bash
set -e
source .env

echo "=== Enabling GCP APIs ==="
gcloud config set project $GCP_PROJECT
gcloud services enable \
  aiplatform.googleapis.com \
  container.googleapis.com \
  artifactregistry.googleapis.com \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  storage.googleapis.com \
  logging.googleapis.com \
  monitoring.googleapis.com

echo "=== Creating GCS bucket ==="
gsutil mb -p $GCP_PROJECT -l $GCP_REGION $GCS_BUCKET || echo "Bucket already exists"

echo "=== Creating Artifact Registry ==="
gcloud artifacts repositories create ml-images \
  --repository-format=docker \
  --location=$GCP_REGION \
  --description="Medical coding ML images" || echo "Registry already exists"

echo "=== Creating training service account ==="
gcloud iam service-accounts create medical-coding-trainer \
  --display-name="Medical Coding Training SA" || echo "SA already exists"

SA_EMAIL="medical-coding-trainer@${GCP_PROJECT}.iam.gserviceaccount.com"

echo "=== Granting IAM roles ==="
for ROLE in roles/storage.objectAdmin roles/aiplatform.user roles/artifactregistry.reader; do
  gcloud projects add-iam-policy-binding $GCP_PROJECT \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="$ROLE"
done

echo "=== Done ==="
echo "Next: run infra/setup_gke.sh when ready to train"