"""Helpers for persisting loss weighting references."""

import json

def save_loss_weights(path, ham_ref, mom_ref, adaptive_weight):
    """Save loss weighting references to JSON."""
    with open(path, 'w') as f:
        json.dump({'ham_ref': ham_ref, 'mom_ref': mom_ref, 'adaptive_weight': adaptive_weight}, f)

def load_loss_weights(path):
    """Load loss weighting references from JSON."""
    with open(path, 'r') as f:
        d = json.load(f)
    return d['ham_ref'], d['mom_ref'], d['adaptive_weight'] 