FROM nvidia/cuda:12.8.0-devel-ubuntu24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends make g++ ca-certificates python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY cuda/ cuda/
COPY Makefile ./
RUN make build NVCCFLAGS="-O3 -std=c++17 -lineinfo -gencode arch=compute_120,code=sm_120"
COPY backend/ backend/
COPY optimizer/ optimizer/
COPY web/ web/
RUN mkdir -p /app/results
ENV PYTHONUNBUFFERED=1 KERNELFORGE_HOST=0.0.0.0 KERNELFORGE_PORT=8765
EXPOSE 8765
CMD ["python3","-m","backend.server"]
