# syntax=docker/dockerfile:1.7
#
# Honua NVIDIA Earth-2 Fire-Weather GP Worker (AWS Batch Managed Spot GPU — 24 GB VRAM)
#
# Runs real open-weights NVIDIA Earth-2 models via earth2studio 1.0.0:
#   - nvidia/corrdiff-era5-hrrr (OpenMDW-1.1, .with_region(), 2-step distilled DiT + NATTEN)
#   - nvidia/stormcast-conus (OpenMDW-1.1, .with_region(), 3 km hourly autoregressive forecast)
#   - nvidia/fourcastnet3 (Apache-2.0, global 0.25 deg prognostic model)
#
# Zero-credential AWS Batch container contract:
#   - Non-root uid 1001:1001
#   - IMDS disabled (AWS_EC2_METADATA_DISABLED=true)
#   - Outputs stay <64 MiB and upload via pre-signed HTTPS PUT

FROM python:3.11-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EARTH2STUDIO_DISABLE_RMM=1 \
    EARTH2STUDIO_ARRAY_BACKEND=torch \
    EARTH2STUDIO_CACHE=/work/models/e2s \
    HF_HOME=/work/models/hf \
    XDG_CACHE_HOME=/work/.cache \
    WARP_CACHE_DIR=/work/.cache/warp \
    HOME=/work \
    HONUA_MODELS_DIR=/work/models \
    HONUA_CUSTOMCODE_WORKDIR=/work/out \
    HONUA_PACK_ENTRYPOINT=packs.earth2_fire_weather.tool:execute \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    AWS_EC2_METADATA_DISABLED=true

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      libgomp1 \
      libeccodes0 \
 && rm -rf /var/lib/apt/lists/* \
 && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# 1. PyTorch 2.9.0 + CUDA 12.6 runtime + exact matching prebuilt NATTEN wheel (zero source compile!)
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 \
      --index-url https://download.pytorch.org/whl/cu126 \
      "torch==2.9.0" \
 && pip install --no-cache-dir --default-timeout=300 --retries 5 --no-deps \
      "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.5/natten-0.21.5%2Btorch290cu126-cp311-cp311-linux_x86_64.whl"

# 2. Earth2Studio 1.0.0 + PhysicsNeMo 2.3.0 + Geo stack
# Install pure-Python/geospatial deps first, then torch-dependent packages with --no-deps
# so existing torch==2.9.0+cu126 & natten-0.21.5+torch290cu126 ABI are strictly preserved!
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 \
      "numpy>=1.26,<2.3" \
      "scipy>=1.15.2" \
      "pandas>=2.2" \
      "pyarrow>=18.0" \
      "xarray>=2024.10" \
      "zarr>=3.1.3" \
      "cftime" \
      "fsspec>=2024.2.0" \
      "gcsfs" \
      "s3fs>=2023.5.0" \
      "h5py>=3.10" \
      "h5netcdf>=1.3" \
      "netCDF4>=1.6.4,<1.7.3" \
      "huggingface-hub>=0.27.0" \
      "loguru" \
      "obspec>=0.1" \
      "obstore>=0.8" \
      "pyproj>=3.7.1" \
      "python-dotenv" \
      "rich" \
      "tqdm>=4.65.0" \
      "omegaconf>=2.3.0" \
      "hydra-core>=1.3.2" \
      "nvtx>=0.2.11" \
      "einops>=0.8.1" \
      "cloudpickle" \
      "orjson" \
      "pyyaml" \
      "safetensors" \
      "rasterio>=1.4" \
      "geopandas>=1.0" \
      "shapely>=2.0" \
      "affine>=2.4" \
      "requests>=2.32" \
 && pip install --no-cache-dir --default-timeout=300 --retries 5 --no-deps \
      "tensordict>=0.6,<0.11" \
      "timm>=1.0.15" \
      "earth2studio==1.0.0" \
      "nvidia-physicsnemo==2.3.0"

# 2b. Additional runtime deps for physicsnemo & tensordict (keeping torch==2.9.0+cu126 untouched)
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 \
      "warp-lang" \
      "jaxtyping" \
      "termcolor" \
      "treelib" \
      "gitpython" \
      "psutil" \
      "pyvers" \
      "importlib-metadata"

# 2c. Matching torchvision for timm (preserving torch==2.9.0+cu126)
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 --no-deps \
      --index-url https://download.pytorch.org/whl/cu126 "torchvision==0.24.0" \
 && pip install --no-cache-dir --default-timeout=300 --retries 5 "pillow"

# 2d. pygrib required at earth2studio.data import time
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 "pygrib"

# 3. Copy and install honua-nvidia-packs
COPY pyproject.toml LICENSE README.md /opt/honua-nvidia-packs/
COPY packs /opt/honua-nvidia-packs/packs
RUN uv pip install --system --no-cache --no-deps /opt/honua-nvidia-packs

# 4. Build-time ABI & Earth-2 import verification (fail fast locally before ECR push!)
RUN python3 -c "import torch, natten, earth2studio, physicsnemo, tensordict, xarray, zarr, obstore, rasterio, geopandas; \
    from physicsnemo.diffusion.noise_schedulers import RectifiedFlowNoiseScheduler, EDMNoiseScheduler; \
    from physicsnemo.models.dit import DiT; \
    from earth2studio.data import ARCO_ERA5, HRRR; \
    from earth2studio.models.dx import CorrDiffEra5Hrrr; \
    from earth2studio.models.px import StormCastCONUS; \
    from packs.earth2_fire_weather.tool import execute; \
    assert torch.__version__.startswith('2.9.0+cu126'), f'Unexpected torch {torch.__version__}'; \
    print('EARTH2 CONTAINER OK:', 'torch', torch.__version__, 'cuda', torch.version.cuda, 'natten', natten.__version__, 'e2s', earth2studio.__version__, 'pnm', physicsnemo.__version__)"

# Non-root user uid 1001 (Honua sanctioned worker uid)
RUN groupadd --gid 1001 --system honua \
 && useradd --uid 1001 --gid 1001 --system --no-create-home --shell /usr/sbin/nologin honua \
 && mkdir -p /work/src /work/out /work/models/hf /work/models/e2s \
 && chown -R 1001:1001 /work

WORKDIR /work

LABEL org.opencontainers.image.title="honua-worker-nvidia-earth2" \
      org.opencontainers.image.description="Honua AWS Batch Managed GPU worker running NVIDIA Earth-2 (CorrDiff CONUS + StormCast CONUS + FourCastNet 3)." \
      org.opencontainers.image.licenses="Apache-2.0" \
      honua.runtime.profile="gpu-nvidia" \
      security.non-root="true" \
      security.user="1001"

USER 1001:1001

ENTRYPOINT ["honua-nvidia-runner"]
