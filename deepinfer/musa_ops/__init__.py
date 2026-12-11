# SPDX-License-Identifier: Apache-2.0
"""MUSA-side operator adapters and compatibility shims.

Modules here are additive only: nothing in this package patches the upstream
tree at import time. Platform activation happens in the platform-selection
layer (T5/T8), which calls the explicit ``install()`` hooks.
"""
