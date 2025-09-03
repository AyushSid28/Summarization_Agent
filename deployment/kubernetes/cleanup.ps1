# PowerShell script to clean up Kubernetes resources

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

# Confirm deletion
Write-Host "This will delete all resources in the summarization-system namespace." -ForegroundColor Yellow
Write-Host "Are you sure you want to continue? (y/n)" -ForegroundColor Yellow
$confirmation = Read-Host

if ($confirmation -ne "y") {
    Write-Host "Cleanup cancelled." -ForegroundColor Green
    exit 0
}

# Delete all resources in the namespace
Write-Host "Deleting all resources in the summarization-system namespace..." -ForegroundColor Yellow
kubectl delete namespace summarization-system

Write-Host "Cleanup complete." -ForegroundColor Green