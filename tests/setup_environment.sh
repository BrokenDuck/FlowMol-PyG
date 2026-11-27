#!/usr/bin/env bash
# A validation environment: intentionally independent of the port's Python 3.13 metadata.
set -euo pipefail
validation_env=${FLOWMOL_VALIDATION_ENV:-/tmp/flowmol-validation-env}
validation_mamba=${FLOWMOL_MAMBA_ROOT:-/tmp/flowmol-mamba}
dgl_source=${FLOWMOL_DGL_SOURCE:-/tmp/dgl-source}
original_source=${FLOWMOL_ORIGINAL_SOURCE:-/tmp/FlowMol-original}
if [[ ! -x "$validation_env/bin/python" ]]; then
    MAMBA_ROOT_PREFIX="$validation_mamba" micromamba create -y -p "$validation_env" -c conda-forge python=3.11 pip
fi
"$validation_env/bin/pip" install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$validation_env/bin/pip" install numpy==1.26.4 scipy==1.17.1 pandas==3.0.6 einops==0.8.2 pytorch-lightning==2.5.2 torch-geometric==2.6.1 torch-ema==0.3 rdkit==2026.9.2 posebusters==0.6.5 useful-rdkit-utils==2.0.1 wandb==0.31.2 py3dmol==3.0.0 pytest==9.2.0
"$validation_env/bin/pip" install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
if [[ ! -d "$dgl_source" ]]; then
    git clone --branch v1.1.3 --depth 1 --recursive --shallow-submodules https://github.com/dmlc/dgl.git "$dgl_source"
fi
cmake -S "$dgl_source" -B "$dgl_source/build" -DUSE_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda -DCUDA_ARCH_NAME=Manual -DCUDA_ARCH_BIN=120 -DCUDA_ARCH_PTX=120 -DBUILD_SPARSE=OFF -DBUILD_TORCH=OFF -DUSE_LIBXSMM=OFF
cmake --build "$dgl_source/build" -j 8
"$validation_env/bin/pip" install --no-build-isolation --no-deps "$dgl_source/python"
if [[ ! -d "$original_source" ]]; then
    git clone https://github.com/Dunni3/FlowMol "$original_source"
    git -C "$original_source" checkout 77cae22174b7792b0e25e9e0414038420736d841
fi
"$validation_env/bin/pip" check
