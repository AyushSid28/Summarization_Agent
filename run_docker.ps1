# PowerShell script to build and run the Docker container for Summarization Agent

# Function to display colored messages
function Write-ColoredMessage {
    param (
        [Parameter(Mandatory=$true)]
        [string]$Message,
        
        [Parameter(Mandatory=$false)]
        [System.ConsoleColor]$ForegroundColor = [System.ConsoleColor]::White
    )
    
    Write-Host $Message -ForegroundColor $ForegroundColor
}

# Function to check if Docker is installed
function Check-DockerInstallation {
    try {
        $dockerVersion = docker --version
        Write-ColoredMessage "Docker is installed: $dockerVersion" -ForegroundColor Green
        return $true
    } catch {
        Write-ColoredMessage "Docker is not installed or not in PATH. Please install Docker Desktop or Docker Engine." -ForegroundColor Red
        return $false
    }
}

# Function to check if current directory is a Git repository
function Check-GitRepository {
    if (Test-Path -Path ".git") {
        Write-ColoredMessage "Current directory is a Git repository." -ForegroundColor Green
        return $true
    } else {
        Write-ColoredMessage "Current directory is not a Git repository." -ForegroundColor Yellow
        
        $repoUrl = Read-Host "Enter the repository URL to clone (or press Enter to continue without cloning)"
        
        if ($repoUrl) {
            Write-ColoredMessage "Cloning repository from $repoUrl..." -ForegroundColor Yellow
            git clone $repoUrl .
            if ($LASTEXITCODE -ne 0) {
                Write-ColoredMessage "Failed to clone repository." -ForegroundColor Red
                return $false
            }
            Write-ColoredMessage "Repository cloned successfully." -ForegroundColor Green
        }
        
        return $true
    }
}

# Function to create .env file if it doesn't exist
function Create-EnvFile {
    if (-not (Test-Path -Path ".env")) {
        Write-ColoredMessage "Creating .env file..." -ForegroundColor Yellow
        
        $openaiApiKey = Read-Host "Enter your OpenAI API key"
        $pineconeApiKey = Read-Host "Enter your Pinecone API key"
        $azureStorageConnectionString = Read-Host "Enter your Azure Storage Connection String"
        
        $envContent = @"
# API Keys
OPENAI_API_KEY=$openaiApiKey
PINECONE_API_KEY=$pineconeApiKey
AZURE_STORAGE_CONNECTION_STRING=$azureStorageConnectionString

# OpenAI Configuration
OPENAI_MODEL=gpt-4
OPENAI_EMBEDDING_MODEL=text-embedding-ada-002

# Pinecone Configuration
PINECONE_ENVIRONMENT=us-west1-gcp
PINECONE_INDEX=legal-documents

# Logging Configuration
LOG_LEVEL=INFO

# Application Configuration
DEBUG=False
TEST_MODE=False
"@
        
        Set-Content -Path ".env" -Value $envContent
        Write-ColoredMessage ".env file created successfully." -ForegroundColor Green
    } else {
        Write-ColoredMessage ".env file already exists." -ForegroundColor Green
    }
}

# Main script execution
Write-ColoredMessage "=== Summarization Agent Docker Setup ===" -ForegroundColor Cyan

# Check if current directory is a Git repository
if (-not (Check-GitRepository)) {
    exit 1
}

# Check if Docker is installed
if (-not (Check-DockerInstallation)) {
    exit 1
}

# Create .env file if it doesn't exist
Create-EnvFile

# Run the Docker build and run script
Write-ColoredMessage "Building and running Docker container..." -ForegroundColor Yellow

# Navigate to the deployment/docker directory
$dockerDir = Join-Path -Path $PSScriptRoot -ChildPath "deployment\docker"

# Check if the directory exists
if (Test-Path -Path $dockerDir) {
    Set-Location -Path $dockerDir
    
    # Run the build_and_run.ps1 script
    $buildScript = Join-Path -Path $dockerDir -ChildPath "build_and_run.ps1"
    if (Test-Path -Path $buildScript) {
        Write-ColoredMessage "Running build_and_run.ps1 script..." -ForegroundColor Yellow
        & $buildScript
    } else {
        Write-ColoredMessage "build_and_run.ps1 script not found. Attempting to build and run manually..." -ForegroundColor Yellow
        
        # Stop and remove existing containers if they exist
        Write-ColoredMessage "Stopping and removing existing containers..." -ForegroundColor Yellow
        try {
            docker stop summarization_agent 2>$null
            docker rm summarization_agent 2>$null
        } catch {
            Write-ColoredMessage "No existing containers to remove." -ForegroundColor Yellow
        }
        
        # Build the Docker image
        Write-ColoredMessage "Building Docker image..." -ForegroundColor Yellow
        docker build -t summarization_agent -f "$dockerDir\Dockerfile" $PSScriptRoot
        
        # Run the Docker container
        Write-ColoredMessage "Running Docker container..." -ForegroundColor Yellow
        docker run -d --name summarization_agent -p 8001:8001 -v "$PSScriptRoot\.env:/app/.env" summarization_agent
        
        # Check if container is running
        Write-ColoredMessage "Checking container status..." -ForegroundColor Yellow
        docker ps -a | Select-String "summarization_agent"
        
        # Display logs
        Write-ColoredMessage "Container logs:" -ForegroundColor Yellow
        docker logs summarization_agent
    }
    
    # Return to the original directory
    Set-Location -Path $PSScriptRoot
} else {
    Write-ColoredMessage "Docker deployment directory not found at: $dockerDir" -ForegroundColor Red
    exit 1
}

Write-ColoredMessage "" -ForegroundColor White
Write-ColoredMessage "Access the application at: http://localhost:8001" -ForegroundColor Green
Write-ColoredMessage "API Documentation: http://localhost:8001/docs" -ForegroundColor Green
Write-ColoredMessage "Web Interface: http://localhost:8001/demo" -ForegroundColor Green
Write-ColoredMessage "" -ForegroundColor White
Write-ColoredMessage "To view logs: docker logs summarization_agent" -ForegroundColor Yellow
Write-ColoredMessage "To stop container: docker stop summarization_agent" -ForegroundColor Yellow
Write-ColoredMessage "To remove container: docker rm summarization_agent" -ForegroundColor Yellow