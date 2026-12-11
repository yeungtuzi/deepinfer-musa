# SPDX-License-Identifier: Apache-2.0
"""MUSA stand-ins for accelerator-only packages.

The submodules (``deep_ep_shim``, ``deep_select_shim``, ``engram_buffer``) are
registered into ``sys.modules`` by ``patch_imports.install_shims``; this file
only makes the directory a package. No eager submodule imports here, so
``import deepinfer`` stays free of torch on non-MUSA environments.
"""
