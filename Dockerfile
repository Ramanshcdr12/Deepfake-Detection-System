# Stage 1: Build React Frontend
FROM node:18-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Serve with Python backend
FROM python:3.10-slim

# Install system dependencies needed for OpenCV, MTCNN, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install CPU torch versions (reduces image size from ~4GB to ~1.2GB)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 --extra-index-url https://download.pytorch.org/whl/cpu

# Install remaining python requirements
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy React built assets
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# Copy the rest of the application files
COPY . .

# Expose port (Hugging Face Spaces uses 7860 by default)
EXPOSE 7860
ENV PORT=7860

# Run the API server
CMD ["python", "app/api_server.py"]
