FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04


# Prevent interactive timezone selection
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.10 and system tools
RUN apt-get update && apt-get install -y \
    software-properties-common \
    build-essential \
    python3-minimal \
    python3.10-venv \
    python3.10-dev \
    python3-pip \
    git \
    curl \
    vim \
    graphviz \
    graphviz-dev \
    python3-tk \
    util-linux \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

## Set python and pip aliases
# RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
#    update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Create virtual environment using Python 3.10
RUN python3.10 -m venv /venv

ENV VIRTUAL_ENV=/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Install TensorFlow 2.12 (GPU version via pip)
RUN pip install --upgrade pip
RUN pip install tensorflow==2.12.0

# Install Hailo DFC and requirements
COPY hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl .
COPY requirements.txt .

RUN pip install hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl && \
    pip install -r requirements.txt

CMD ["bash"]
