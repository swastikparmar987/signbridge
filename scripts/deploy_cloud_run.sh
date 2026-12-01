#!/usr/bin/env bash
# Deploy SignBridge to Google Cloud Run using the root Dockerfile (built on Cloud Build).
# Usage: PROJECT_ID=my-gcp-project REGION=us-central1 ./scripts/deploy_cloud_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-signbridge}"
[[ -z "$PROJECT_ID" ]] && { echo "Set PROJECT_ID or run: gcloud config set project <id>" >&2; exit 1; }

# Pick up GROQ_API_KEY from .env if not already exported (never printed)
if [[ -z "${GROQ_API_KEY:-}" && -f .env ]]; then
  GROQ_API_KEY="$(grep -E '^GROQ_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '"'"'"')"
fi

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "$PROJECT_ID"

ENV_VARS="SIGNBRIDGE_HOST=0.0.0.0"
[[ -n "${GROQ_API_KEY:-}" ]] && ENV_VARS="${ENV_VARS},GROQ_API_KEY=${GROQ_API_KEY}"

gcloud run deploy "$SERVICE" \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --source . \
  --allow-unauthenticated \
  --port 8080 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 300 \
  --min-instances 0 \
  --max-instances 3 \
  --cpu-boost \
  --set-env-vars "$ENV_VARS"

gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)'
