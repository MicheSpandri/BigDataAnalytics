FROM spark

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3-pip \
        libblas3 \
        liblapack3 && \
    pip3 install --no-cache-dir numpy==1.26.4 && \
    rm -rf /var/lib/apt/lists/*

USER spark
