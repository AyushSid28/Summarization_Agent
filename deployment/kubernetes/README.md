# Kubernetes Deployment for Legal Document Summarization System

This guide explains how to deploy the Legal Document Summarization System on a Kubernetes cluster with monitoring capabilities.

## Prerequisites

- A Kubernetes cluster (local like Minikube/Kind or cloud-based)
- `kubectl` CLI tool installed and configured
- Docker registry access (Docker Hub or private registry)

## Components

The Kubernetes deployment includes:

1. **Summarization API**: The main application
2. **Prometheus**: For metrics collection
3. **Grafana**: For metrics visualization
4. **OpenTelemetry Collector**: For telemetry data collection

## Configuration

### Secrets

Create a Kubernetes secret for your API keys:

```bash
kubectl create secret generic summarization-api-secrets \
  --from-literal=OPENAI_API_KEY=your_openai_key \
  --from-literal=PINECONE_API_KEY=your_pinecone_key \
  --from-literal=AZURE_STORAGE_CONNECTION_STRING=your_azure_connection_string
```

## Deployment

### Deploy the Application

```bash
# Deploy the application
kubectl apply -f app-deployment.yaml
kubectl apply -f app-service.yaml

# Deploy monitoring stack
kubectl apply -f prometheus/
kubectl apply -f grafana/
kubectl apply -f otel-collector/
```

### Access the Services

Once deployed, you can access the services:

```bash
# Get the service URLs
kubectl get svc
```

Depending on your Kubernetes setup:

- For cloud providers with LoadBalancer support, services will get external IPs
- For local clusters, use port-forwarding:

```bash
# Forward the API service
kubectl port-forward svc/summarization-api 8001:8001

# Forward Prometheus
kubectl port-forward svc/prometheus 9090:9090

# Forward Grafana
kubectl port-forward svc/grafana 3000:3000
```

## Scaling

You can scale the application horizontally:

```bash
kubectl scale deployment summarization-api --replicas=3
```

## Monitoring

- **Prometheus**: Access metrics at http://localhost:9090 when port-forwarded
- **Grafana**: Access dashboards at http://localhost:3000 when port-forwarded (login with admin/admin)

## Troubleshooting

### Check Pod Status

```bash
kubectl get pods
kubectl describe pod <pod-name>
kubectl logs <pod-name>
```

### Check Service Connectivity

```bash
kubectl get svc
kubectl describe svc summarization-api
```

### Restart Deployments

```bash
kubectl rollout restart deployment summarization-api
```