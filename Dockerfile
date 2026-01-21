# Use a lightweight Python base
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies (needed for compiling llama-cpp)
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements FIRST (to cache dependencies)
COPY requirements.txt .

# Install Python packages
# specific install for llama-cpp to ensure CPU support is enabled
RUN CMAKE_ARGS="-DLLAMA_BLAS=ON -DLLAMA_VENDOR=OpenBLAS" pip install llama-cpp-python
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY src/ ./src
# Copy the models folder (Crucial!)
# COPY models/ ./models

# Expose the port
EXPOSE 8000

# Command to run the server
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]