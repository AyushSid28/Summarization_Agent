# Deployment Guide for Legal Document Summarization System

This directory contains all deployment-related files for the Legal Document Summarization System.

## Directory Structure

```
deployment/
├── docker/                  # Docker deployment files
│   ├── Dockerfile           # Main application Dockerfile
│   ├── docker-compose.yml   # Docker Compose configuration
│   ├── .dockerignore        # Docker ignore file
│   └── build_and_run.ps1    # PowerShell script to build and run Docker container
├── kubernetes/              # Kubernetes deployment files
│   ├── app-deployment.yaml  # Application deployment
│   ├── app-service.yaml     # Application service
│   ├── prometheus/          # Prometheus configuration
│   ├── grafana/             # Grafana configuration
│   └── otel-collector/      # OpenTelemetry Collector configuration
└── monitoring/              # Monitoring configuration
    ├── prometheus.yml       # Prometheus configuration
    ├── otel-collector-config.yaml  # OpenTelemetry Collector configuration
    └── grafana/             # Grafana dashboards and configuration
```

## Docker Deployment

For Docker deployment instructions, see [Docker README](docker/README.md).

## Kubernetes Deployment

For Kubernetes deployment instructions, see [Kubernetes README](kubernetes/README.md).

## Monitoring

The system includes monitoring with Prometheus, Grafana, and OpenTelemetry. For more information, see [Monitoring README](monitoring/README.md).