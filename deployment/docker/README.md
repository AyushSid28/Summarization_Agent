# Docker Setup for Legal Document Summarization System

This guide explains how to run the Legal Document Summarization System using Docker with monitoring capabilities via Prometheus, Grafana, and OpenTelemetry.

## Prerequisites

- Docker and Docker Compose installed on your system
- The required API keys in your `.env` file:
  - `OPENAI_API_KEY`
  - `PINECONE_API_KEY`
  - `AZURE_STORAGE_CONNECTION_STRING`

## Components

The Docker setup includes the following components:

1. **Summarization API**: The main Python application
2. **Prometheus**: For metrics collection and storage
3. **Grafana**: For metrics visualization and dashboards
4. **OpenTelemetry Collector**: For collecting and exporting telemetry data

## Directory Structure

```
├── Dockerfile                    # Main application Dockerfile
├── docker-compose.yml            # Docker Compose configuration
├── prometheus.yml               # Prometheus configuration
├── otel-collector-config.yaml   # OpenTelemetry Collector configuration
├── grafana/                     # Grafana configuration
│   ├── provisioning/            # Grafana provisioning
│   │   ├── datasources/         # Datasource configurations
│   │   │   └── prometheus.yml   # Prometheus datasource
│   │   └── dashboards/          # Dashboard configurations
│   │       └── dashboard.yml    # Dashboard provisioning
│   └── dashboards/              # Dashboard definitions
│       └── summarization_api_dashboard.json  # API dashboard
```

## Building and Running

1. **Build and start the containers**:

   ```bash
   docker-compose up -d
   ```

2. **Access the services**:

   - Summarization API: http://localhost:8005
   - API Documentation: http://localhost:8001/docs
   - Web Interface: http://localhost:8001/demo
   - Prometheus: http://localhost:9090
   - Grafana: http://localhost:3000 (login with admin/admin)

3. **Stop the containers**:

   ```bash
   docker-compose down
   ```

## Monitoring

### Prometheus

Prometheus collects metrics from the Summarization API and the OpenTelemetry Collector. You can access the Prometheus UI at http://localhost:9090 to query metrics and create basic visualizations.

### Grafana

Grafana provides more advanced visualization capabilities. A pre-configured dashboard for the Summarization API is included. To access it:

1. Open http://localhost:3000
2. Log in with username `admin` and password `admin`
3. Navigate to Dashboards > Summarization API Dashboard

### OpenTelemetry

The application is instrumented with OpenTelemetry to provide distributed tracing and metrics. The OpenTelemetry Collector receives telemetry data from the application and exports it to Prometheus for metrics and logging for traces.

## Customization

### Adding Custom Dashboards

To add custom Grafana dashboards:

1. Create a new JSON dashboard file in the `grafana/dashboards/` directory
2. Update the `grafana/provisioning/dashboards/dashboard.yml` file if needed

### Modifying Prometheus Configuration

To change what Prometheus monitors, edit the `prometheus.yml` file and restart the containers:

```bash
docker-compose restart prometheus
```

### Scaling

To scale the application for production use, consider:

1. Using a production-grade database for Prometheus
2. Setting up alerting in Prometheus and Grafana
3. Configuring persistent storage for metrics data

## Troubleshooting

### Viewing Logs

To view logs from a specific container:

```bash
docker-compose logs -f app  # For the main application
docker-compose logs -f prometheus  # For Prometheus
docker-compose logs -f grafana  # For Grafana
docker-compose logs -f otel-collector  # For OpenTelemetry Collector
```

### Common Issues

- **Missing environment variables**: Ensure all required variables are set in the `.env` file
- **Port conflicts**: If ports are already in use, modify the port mappings in `docker-compose.yml`
- **Container not starting**: Check the logs for specific error messages