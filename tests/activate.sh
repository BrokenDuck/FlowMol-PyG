# Source this file from any directory to use the validation environment and local port.
flowmol_validation_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="${FLOWMOL_VALIDATION_ENV:-/tmp/flowmol-validation-env}/bin:$PATH"
export PYTHONPATH="$flowmol_validation_root/src${PYTHONPATH:+:$PYTHONPATH}"
export DGLBACKEND=pytorch
export MPLCONFIGDIR=/tmp/flowmol-mpl
# Loading pretrained models currently requires repository-relative data paths.
# Run from the repository root, or pass absolute histogram/marginal paths explicitly.
unset flowmol_validation_root
