"""Pi3X finetuning package: faithful upstream loss, training-head patch, and
the Scaffold3D-precomputed data pipeline with ggptsfm conditioning.

Layout:
    loss.py        - upstream Pi3XLoss port (see file docstring for provenance)
    model_patch.py - training-branch forward head + strict-fp32 loss guard
    geometry.py    - pixel-frame conversions between repo and Pi3X conventions
    conditioning.py- scaffold caches / GT geometry -> Pi3X conditioning tensors
    data.py        - N-view reader over precomputed sample roots + block sampler
"""
