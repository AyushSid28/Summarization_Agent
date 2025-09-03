# PowerShell script to apply Kubernetes configuration

# Check if kubectl is installed
if (-not (Get-Command kubectl -ErrorAction SilentlyContinue)) {
    Write-Host "Error: kubectl is not installed or not in the PATH." -ForegroundColor Red
    Write-Host "Please install kubectl and try again." -ForegroundColor Red
    exit 1
}

# Check if we're connected to a Kubernetes cluster
try {
    $context = kubectl config current-context
    Write-Host "Connected to Kubernetes cluster: $context" -ForegroundColor Green
} catch {
    Write-Host "Error: Not connected to a Kubernetes cluster." -ForegroundColor Red
    Write-Host "Please configure kubectl to connect to your cluster and try again." -ForegroundColor Red
    exit 1
}

# Build the Docker image if it doesn't exist
if (-not (docker images -q summarization-agent:latest)) {
    Write-Host "Building Docker image..." -ForegroundColor Yellow
    docker build -t summarization-agent:latest -f ../docker/Dockerfile ../..
}

# Apply the Kubernetes configuration
Write-Host "Applying Kubernetes configuration..." -ForegroundColor Yellow
kubectl apply -k .

# Wait for deployments to be ready
Write-Host "Waiting for deployments to be ready..." -ForegroundColor Yellow
kubectl wait --namespace=summarization-system --for=condition=available --timeout=300s deployment/summarization-api
kubectl wait --namespace=summarization-system --for=condition=available --timeout=300s deployment/prometheus
kubectl wait --namespace=summarization-system --for=condition=available --timeout=300s deployment/grafana
kubectl wait --namespace=summarization-system --for=condition=available --timeout=300s deployment/otel-collector

# Display service information
Write-Host "\nService information:" -ForegroundColor Green
kubectl get svc -n summarization-system

# Set up port forwarding for local access
Write-Host "\nSetting up port forwarding for local access..." -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop port forwarding when done." -ForegroundColor Yellow

Start-Process -NoNewWindow powershell -ArgumentList "-Command", "kubectl port-forward -n summarization-system svc/summarization-api 8005:8005"
Start-Process -NoNewWindow powershell -ArgumentList "-Command", "kubectl port-forward -n summarization-system svc/prometheus 9090:9090"
Start-Process -NoNewWindow powershell -ArgumentList "-Command", "kubectl port-forward -n summarization-system svc/grafana 3000:3000"

Write-Host "\nAccess the services at:" -ForegroundColor Green
Write-Host "Summarization API: http://localhost:8005" -ForegroundColor Cyan
Write-Host "API Documentation: http://localhost:8005/docs" -ForegroundColor Cyan
Write-Host "Web Interface: http://localhost:8005/demo" -ForegroundColor Cyan
Write-Host "Prometheus: http://localhost:9090" -ForegroundColor Cyan
Write-Host "Grafana: http://localhost:3000 (login with admin/admin)" -ForegroundColor Cyan