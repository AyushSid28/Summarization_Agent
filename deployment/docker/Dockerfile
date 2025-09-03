FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies including those needed for OpenCV and PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    poppler-utils \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt ./
# Install Python dependencies
RUN pip install --upgrade pip
# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port for the API
EXPOSE 8005

# Command to run the application using uvicorn
CMD ["uvicorn", "src.summarization_api:app", "--host", "0.0.0.0", "--port", "8005"]