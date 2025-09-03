# Monitoring Setup for Legal Document Summarization System

This guide explains the monitoring setup for the Legal Document Summarization System using Prometheus, Grafana, and OpenTelemetry.

## Components

### Prometheus

Prometheus is used for collecting and storing metrics from the application and the OpenTelemetry Collector.

- **Configuration**: `prometheus.yml` defines scrape targets and intervals
- **Metrics**: Available at http://localhost:9090 when running locally
- **Targets**: View scrape targets at http://localhost:9090/targets

### Grafana

Grafana provides visualization dashboards for the metrics collected by Prometheus.

- **Dashboards**: Pre-configured dashboards are available in the `grafana/dashboards` directory
- **Access**: Available at http://localhost:3000 when running locally
- **Login**: Default credentials are admin/admin

### OpenTelemetry Collector

The OpenTelemetry Collector receives telemetry data from the application and exports it to Prometheus.

- **Configuration**: `otel-collector-config.yaml` defines receivers, processors, and exporters
- **Metrics**: Exports metrics to Prometheus in the `summarization_api` namespace

## Metrics

The system collects the following metrics:

- **HTTP Request Metrics**:
  - Request count
  - Request duration
  - Request size
  - Response size
  - Status codes

- **Application Metrics**:
  - Summarization processing time
  - Token usage
  - API calls
  - Error rates

## Dashboards

The following Grafana dashboards are available:

- **Summarization API Dashboard**: Overview of API performance and usage
- **System Dashboard**: System-level metrics (CPU, memory, etc.)

## Alerting

Alerts can be configured in Grafana based on the collected metrics. Common alerts include:

- High error rate
- Slow response time
- High resource usage

## Troubleshooting

### No Data in Grafana

If you see "No Data" in Grafana dashboards:

1. Check Prometheus targets at http://localhost:9090/targets
2. Ensure the application is generating metrics by making API requests
3. Verify the Prometheus data source is correctly configured in Grafana
4. Adjust the time range in Grafana to "Last 5 minutes"

### OpenTelemetry Collector Issues

If metrics aren't being collected:

1. Check the OpenTelemetry Collector logs
2. Verify the collector configuration in `otel-collector-config.yaml`
3. Ensure the application is correctly configured to send telemetry to the collector