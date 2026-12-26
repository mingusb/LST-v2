#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="masterpiece_ultimate"
MAMBA_BIN="/home/b/miniforge3/bin/mamba"
ENV_PATH="/home/b/miniforge3/envs/${ENV_NAME}"

echo "=== 1. Deleting existing environment '${ENV_NAME}' ==="
if [ -d "$ENV_PATH" ] || "$MAMBA_BIN" env list | grep -q "$ENV_NAME"; then
    echo "Removing existing environment '${ENV_NAME}'..."
    "$MAMBA_BIN" env remove -y -n "$ENV_NAME"
    rm -rf "$ENV_PATH"
else
    echo "No existing environment found."
fi

echo "=== 2. Creating fresh environment '${ENV_NAME}' with Python 3.10 ==="
"$MAMBA_BIN" create -y -n "$ENV_NAME" python=3.10

echo "=== 3. Installing GPU & Scientific Stack via Mamba ==="
"$MAMBA_BIN" install -y -n "$ENV_NAME" \
  -c rapidsai -c pytorch -c nvidia -c conda-forge \
  cudf=24.12 cugraph=24.12 cuml=24.12 cupy \
  pytorch::pytorch pytorch-cuda=12.4 \
  pyvista vispy networkx scipy polars xarray plotly cusignal

echo "=== 4. Installing PyPI Stack via Pip (Consolidated & Safe) ==="
"$ENV_PATH/bin/pip" install --no-deps \
  taichi warp-lang tensorrt nvidia-modulus torch-geometric faiss-cpu kornia kaleido \
  colorama dill xxhash tqdm kornia_rs treelib s3fs \
  tensorrt_cu13 tensorrt_cu13_libs tensorrt_cu13_bindings

echo "=== 5. Verification ==="
if [ -f "./generate_diagram.py" ]; then
    echo "Running verification script..."
    chmod +x ./generate_diagram.py
    ./generate_diagram.py
else
    echo "Verification script generate_diagram.py not found in current directory."
fi

echo "=== Setup Completed Successfully! ==="
