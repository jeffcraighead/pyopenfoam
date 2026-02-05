FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get -y install \
    apt-utils wget software-properties-common \
    python3-full python3-pip python3-venv \
    libgl1-mesa-glx libglib2.0-0 xvfb \
    && rm -rf /var/lib/apt/lists/*

# Install OpenFOAM 12
RUN wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc && \
    add-apt-repository http://dl.openfoam.org/ubuntu && \
    apt-get update && \
    apt-get -y install openfoam12 && \
    rm -rf /var/lib/apt/lists/*

# Source OpenFOAM environment
RUN echo ". /opt/openfoam12/etc/bashrc" >> /etc/bash.bashrc

# Set up Python environment
WORKDIR /app
COPY requirements.txt .
RUN python3 -m venv /app/venv && \
    /app/venv/bin/pip install --upgrade pip && \
    /app/venv/bin/pip install -r requirements.txt

# Copy application code
COPY . /app/

# Install package
RUN /app/venv/bin/pip install -e .

ENV PATH="/app/venv/bin:$PATH"
ENV VIRTUAL_ENV="/app/venv"

EXPOSE 8000

CMD ["bash", "-c", "source /opt/openfoam12/etc/bashrc && python -m uvicorn server.app:app --host 0.0.0.0 --port 8000"]
