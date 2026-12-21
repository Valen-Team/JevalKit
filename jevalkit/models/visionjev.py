"""VisionJEV's published d3-compatible checkpoint, with its own model identity."""

from .d3 import D3Model


class VisionJEVModel(D3Model):
    """Reuse the native d3 adapter for VisionJEV's text/image typed decisions."""
