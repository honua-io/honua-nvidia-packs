# syntax=docker/dockerfile:1.7
#
# Honua NVIDIA GeoAI GP Worker (AWS Batch Managed GPU — RuntimeProfile: gpu-nvidia)
#
# Runs REAL NVIDIA GeoNeMo `packs/clay` (`geonemo.packs.clay.encoder.ClayEncoder` +
# pinned Clay-foundation/model@f14e698f3c237cabf8d28dec669a362d66625381) inside
# Honua's zero-credential AWS Batch container contract:
#   - Non-root uid 1001:1001
#   - IMDS disabled (AWS_EC2_METADATA_DISABLED=true; host Launch Template hop_limit=1)
#   - Pinned clay-v1.5.ckpt (SHA-256 verified) synced into /work/models at job start
#   - Outputs stay <64 MiB and upload over plain HTTPS (Job Artifact Broker or pre-signed PUT)

ARG NVIDIA_BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${NVIDIA_BASE_IMAGE} AS runtime

ARG GEONEMO_GIT_REF=main
ARG CLAY_SOURCE_SHA=f14e698f3c237cabf8d28dec669a362d66625381
ARG S5CMD_VERSION=2.3.0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/geonemo \
    HONUA_MODELS_DIR=/work/models \
    HONUA_CUSTOMCODE_WORKDIR=/work/out \
    GDAL_NUM_THREADS=ALL_CPUS \
    GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR \
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif,.tiff,.ovr \
    GDAL_HTTP_MAX_REDIRECTS=0 \
    HONUA_PACK_STRICT_INPUTS=1 \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    GDAL_HTTP_MAX_RETRY=3 \
    GDAL_HTTP_RETRY_DELAY=1 \
    AWS_NO_SIGN_REQUEST=YES \
    AWS_EC2_METADATA_DISABLED=true

# System curl, git, uv, and s5cmd (parallel S3 weight sync without container IAM role)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
 && rm -rf /var/lib/apt/lists/* \
 && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
 && curl -LsSf "https://github.com/peak/s5cmd/releases/download/v${S5CMD_VERSION}/s5cmd_${S5CMD_VERSION}_Linux-64bit.tar.gz" \
    | tar -xz -C /usr/local/bin s5cmd \
 && chmod +x /usr/local/bin/s5cmd

# Install geospatial stack + NVIDIA GeoNeMo Clay encoder runtime deps (matching packs/clay/images/Dockerfile)
RUN uv pip install --system --no-cache \
      "timm==1.0.22" \
      "einops==0.8.1" \
      "rasterio>=1.4" \
      "geopandas>=1.0" \
      "shapely>=2.0" \
      "pyproj>=3.6" \
      "pyarrow>=16.0" \
      "pystac-client>=0.8" \
      "requests>=2.32" \
 && git clone https://github.com/Clay-foundation/model.git /opt/clay-source \
 && git -C /opt/clay-source checkout "${CLAY_SOURCE_SHA}" \
 && uv pip install --system --no-cache --no-deps /opt/clay-source \
 && git clone --depth 1 --branch "${GEONEMO_GIT_REF}" https://github.com/NVIDIA/GeoNeMo.git /opt/geonemo-src \
 && mkdir -p /opt/geonemo/geonemo/packs \
 && cp -r /opt/geonemo-src/packs/clay /opt/geonemo/geonemo/packs/clay \
 && cp -r /opt/geonemo-src/packs/sentinel /opt/geonemo/geonemo/packs/sentinel \
 && touch /opt/geonemo/geonemo/__init__.py /opt/geonemo/geonemo/packs/__init__.py \
 && rm -rf /opt/geonemo-src/.git

# Copy and install honua-nvidia-packs
COPY pyproject.toml LICENSE README.md /opt/honua-nvidia-packs/
COPY packs /opt/honua-nvidia-packs/packs
RUN uv pip install --system --no-cache --no-deps /opt/honua-nvidia-packs

COPY worker-nvidia-geoai/entrypoint.sh /usr/local/bin/honua-gpu-entrypoint
RUN chmod +x /usr/local/bin/honua-gpu-entrypoint

# Build-time ABI & REAL NVIDIA GeoNeMo ClayEncoder import smoke check!
RUN python3 -c "import torch, timm, einops, rasterio, geopandas, shapely, pyarrow, packs; \
    from claymodel.finetune.embedder.factory import EmbeddingEncoder; \
    from geonemo.packs.clay.encoder import ClayEncoder; \
    from geonemo.packs.clay.profile import CHECKPOINT_SHA256, SPACE_ID; \
    print('GeoNeMo ClayEncoder OK:', SPACE_ID[:28], 'ckpt_sha:', CHECKPOINT_SHA256[:12], 'torch:', torch.__version__, 'cuda:', torch.version.cuda)" \
 && command -v s5cmd \
 && command -v honua-nvidia-runner

# Non-root user uid 1001 (matches Honua's sanctioned worker uid)
RUN groupadd --gid 1001 --system honua \
 && useradd --uid 1001 --gid 1001 --system --no-create-home --shell /usr/sbin/nologin honua \
 && mkdir -p /work/src /work/out /work/models \
 && chown -R 1001:1001 /work

WORKDIR /work

LABEL org.opencontainers.image.title="honua-worker-nvidia-geoai" \
      org.opencontainers.image.description="Honua AWS Batch Managed GPU worker running NVIDIA GeoNeMo packs/clay." \
      org.opencontainers.image.licenses="Apache-2.0" \
      honua.runtime.profile="gpu-nvidia" \
      security.non-root="true" \
      security.user="1001"

USER 1001:1001

ENTRYPOINT ["/usr/local/bin/honua-gpu-entrypoint"]
