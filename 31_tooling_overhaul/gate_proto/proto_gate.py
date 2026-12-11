#!/usr/bin/env python3
"""
proto_gate.py  —  Prototype classifier for gate tokens.

Feature vector v2 (8-d, uses lib31_ext fields):
  [0] approach_peak_fd  / LOG_VOCAB      full-dwell approach maximum (not lib31's 3-tok proxy)
  [1] dwell_before      / 20  clip [0,1]
  [2] post_committed    / 30  clip [0,1]
  [3] two_stroke        0.0 / 1.0
  [4] approach_mean_tail                  sustained tail mass through approach (replaces tail_at_t)
  [5] delta_h           / 3.0 clip [0,1]
  [6] approach_n_peaks  / 3.0 clip [0,1]  oscillation count; proxy for arc cardinality
  [7] exit_fd           / LOG_VOCAB       fold depth at first contested token after committed run

Falls back gracefully when lib31_ext fields are absent (old-style gate dict):
  approach_peak_fd → pre_fold_depth
  approach_mean_tail → tail_at_t (or 0.0)
  approach_n_peaks → 0
  exit_fd → 0.0
"""
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib31 import LOG_VOCAB

THRESHOLD       = 0.5
AMBIGUITY_RATIO = 1.3

FEATURE_SCALES = np.array([
    LOG_VOCAB,  # approach_peak_fd
    20.0,       # dwell_before
    30.0,       # post_committed
    1.0,        # two_stroke
    1.0,        # approach_mean_tail  (already [0,1])
    3.0,        # delta_h
    3.0,        # approach_n_peaks
    LOG_VOCAB,  # exit_fd
])


def gate_feature_vector(gate, post_committed=None):
    """
    8-d normalised feature vector.

    Accepts either an extended gate dict (from lib31_ext.gate_events_extended)
    or an old-style lib31 gate dict with an explicit post_committed argument.
    """
    # post_committed: prefer gate dict field, fall back to explicit arg
    post = gate.get("post_committed", post_committed if post_committed is not None else 0)

    # approach_peak_fd: prefer extended field, fall back to lib31's 3-token proxy
    peak_fd = gate.get("approach_peak_fd", gate.get("pre_fold_depth", 0.0))

    # approach_mean_tail: prefer extended field, fall back to tail_at_t
    mean_tail = gate.get("approach_mean_tail", gate.get("tail_at_t") or 0.0)

    n_peaks = float(gate.get("approach_n_peaks", 0))
    exit_fd = float(gate.get("exit_fd") or 0.0)

    raw = np.array([
        float(peak_fd),
        float(gate["dwell_before"]),
        float(post),
        1.0 if gate["two_stroke"] else 0.0,
        float(mean_tail),
        float(gate["delta_h"]),
        n_peaks,
        exit_fd,
    ])
    return np.clip(raw / FEATURE_SCALES, 0.0, 1.0).tolist()


class PrototypeClassifier:
    """
    Nearest-prototype L2 classifier in normalised 8-d gate feature space.

    Result dict keys:
      label       : type string, "ambiguous", or "novel"
      d_min       : distance to nearest prototype
      nearest     : (type_label, distance)
      second      : (type_label, distance) or None
      ambiguous   : True if torn between two known types
      novel       : True if far from all known types
      feature_vector : the 8-d input vector
    """

    def __init__(self, prototypes_path=None):
        if prototypes_path is None:
            prototypes_path = Path(__file__).parent / "prototypes.json"
        with open(prototypes_path) as f:
            protos = json.load(f)
        self.labels  = [p["type"]     for p in protos]
        self.vectors = np.array([p["features"] for p in protos])
        self.meta    = protos

    def classify(self, gate, post_committed=None):
        fv    = np.array(gate_feature_vector(gate, post_committed))

        # pad or trim if prototype dim != current dim (version mismatch)
        pv = self.vectors
        if pv.shape[1] != len(fv):
            dim = min(pv.shape[1], len(fv))
            pv  = pv[:, :dim]
            fv  = fv[:dim]

        dists  = np.linalg.norm(pv - fv, axis=1)
        order  = np.argsort(dists)
        d_min  = float(dists[order[0]])
        d_2nd  = float(dists[order[1]]) if len(order) > 1 else float("inf")
        near   = self.labels[order[0]]
        second = self.labels[order[1]] if len(order) > 1 else None

        if d_min < THRESHOLD:
            label, ambiguous, novel = near, False, False
        elif d_2nd / (d_min + 1e-9) < AMBIGUITY_RATIO:
            label, ambiguous, novel = "ambiguous", True, False
        else:
            label, ambiguous, novel = "novel", False, True

        return dict(
            label=label, d_min=d_min,
            nearest=(near, d_min),
            second=(second, d_2nd),
            ambiguous=ambiguous, novel=novel,
            feature_vector=fv.tolist(),
        )

    def is_unclear(self, result):
        return result["ambiguous"] or result["novel"]
