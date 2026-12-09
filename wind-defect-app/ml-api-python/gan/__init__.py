"""US-GAN-02 foundation: governed synthetic defect generation.

This package is import-light on purpose. It never imports a detector (YOLO) and never
touches the inference pipeline. Only procedural-v2 is executable; translation and
inpainting backends are disabled declarations gated by US-GAN-09.
"""

__version__ = "0.1.0-foundation"
