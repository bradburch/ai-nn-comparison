FROM pytorch/pytorch:2.8.0-cuda12.9-cudnn9-runtime

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ ./src/

# Set default command (adjust as needed)
CMD ["bash"]
