"""Human-review candidate workflow for the first meaningful CycleGAN experiment (verified healthy blade -> verified erosion blade).

This package ONLY prepares candidates and records HUMAN verdicts. It never classifies anything, never reads or shows defect
predictions (model-predicted blade boxes are used for crop placement only), never creates trainA/trainB, and never runs CycleGAN.
"""
