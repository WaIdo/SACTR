"""SACTR: Subspace-Augmented Cross-Token Reconstruction.

Importing this package adds the repository root to sys.path so that the shared
helpers (resnet, mfa, data_loader, cmship_dataset, eval_metrics, utils,
random_erasing) can be imported.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
