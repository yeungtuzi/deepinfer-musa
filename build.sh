#!/bin/bash
# build.sh -- DeepInfer build entry (nvidia | ascend | musa).

set -euo pipefail

case "${DEEPINFER_ACCELERATOR:-}" in
    nvidia|ascend|musa) ;;
    *)
        echo "Usage: DEEPINFER_ACCELERATOR=nvidia|ascend|musa $0" >&2
        exit 1
        ;;
esac

# Install other Python dependencies. MUSA runs in container `deepinfer-musa`, where the
# validated set is already installed against the torch-compatible numpy 1.23.5 (see
# requirements-musa.txt and docs/musa/T4_DEPS_LOG.md). Only packages that are actually
# missing are installed, each with the pin from requirements-musa.txt: a plain
# `pip install -r` resolves xgrammar->numpy (no pin) and upgrades numpy to 2.2.6, which
# breaks torch.from_numpy and trips the setuptools pyproject `project.license` schema.
_reqs="requirements-${DEEPINFER_ACCELERATOR}.txt"
if [ "${DEEPINFER_ACCELERATOR}" = musa ]; then
    _missing=""
    while IFS= read -r _line; do
        _line="${_line%%#*}"
        _line="${_line//[[:space:]]/}"
        [ -n "$_line" ] || continue
        _pkg="${_line%%==*}"
        python3 - "$_pkg" <<'EOF' || _missing="$_missing $_line"
import importlib.metadata as md
import sys

try:
    md.distribution(sys.argv[1])
except md.PackageNotFoundError:
    sys.exit(1)
EOF
    done < "$_reqs"
    if [ -n "$_missing" ]; then
        echo "ℹ️  musa: installing missing requirements:${_missing}"
        # shellcheck disable=SC2086
        pip install --root-user-action=ignore ${_missing} \
            || pip install --root-user-action=ignore --no-index ${_missing}
    else
        echo "ℹ️  musa: all requirements in $_reqs already importable; numpy stays at $(python3 -c 'import numpy; print(numpy.__version__)')"
    fi
else
    pip install -r "$_reqs"
fi

if [ "${DEEPINFER_ACCELERATOR}" = nvidia ]; then
    # Patch NCCL to 2.32.3
    pip install --no-deps --force-reinstall nvidia-nccl-cu13==2.32.3
fi

if [ "${DEEPINFER_ACCELERATOR}" = musa ]; then
    # The 4 vendored packages (DeepSelect/FlashMLA/DeepEP/DeepGEMM) are replaced by
    # MUSA stand-ins handled separately; scripts/build_vendor.sh has no musa target.
    echo "ℹ️  musa: skipping scripts/build_vendor.sh (vendored packages use MUSA stand-ins)"
else
    # Build and install vendored dependencies
    bash ./scripts/build_vendor.sh
fi

# Build DeepInfer
bash ./scripts/build.sh build

echo "✅ DeepInfer is successfully built"
