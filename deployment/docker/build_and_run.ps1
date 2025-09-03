# PowerShell script to build and run the Docker container

# Stop and remove existing containers if they exist
Write-Host "Stopping and removing existing containers..."
try {
    docker stop summarization_agent 2>$null
    docker rm summarization_agent 2>$null
} catch {
    Write-Host "No existing containers to remove."
}

# Navigate to the root directory of the project
$rootDir = (Get-Item $PSScriptRoot).Parent.Parent.FullName
Write-Host "Using project root directory: $rootDir"

# Build the Docker image
Write-Host "Building Docker image..."
docker build -t summarization_agent -f "$PSScriptRoot\Dockerfile" "$rootDir"

# Run the Docker container
Write-Host "Running Docker container..."
docker run -d --name summarization_agent -p 8001:8001 -v "$rootDir\.env:/app/.env" summarization_agent

# Check if container is running
Write-Host "Checking container status..."
docker ps -a | Select-String "summarization_agent"

# Display logs
Write-Host "Container logs:"
docker logs summarization_agent

Write-Host ""
Write-Host "Access the application at: http://localhost:8001"
Write-Host "API Documentation: http://localhost:8001/docs"
Write-Host "Web Interface: http://localhost:8001/demo"