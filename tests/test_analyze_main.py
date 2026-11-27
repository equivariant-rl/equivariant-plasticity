"""
Tests for the main-grid statistics.
"""

import numpy as np
import scripts.analyze_main as am

def test_probe_outcome_is_zero_when_continual_equals_reference(): 
    C = np.full((4, 10), 0.3) 
    R = np.full((3, 10), 0.3)

    np.testing.assert_allclose(am.probe_outcome(C, R), 0.0)

def test_probe_outcome_is_log_ratio():
    """
    Continual twice the reference on every task -> log(2) for every seed
    """
    C = np.full((4, 10), 0.4) 
    R = np.full((3, 10), 0.2) 
    np.testing.assert_allclose(am.probe_outcome(C, R), np.log(2.0)) 

def test_gap_outcome_sign(): 
    """
    Continual reaches half the reference AUC -> gap 0.5 (plasticity loss is positive)
    """
    C = np.full((2, 10), 250.0) 
    R = np.full((2, 10), 500.0) 
    np.testing.assert_allclose(am.gap_outcome(C, R), 0.5) 

def test_holm_matches_hand_computation():
    """
    p = [0.01, 0.04]: sorted ranks give 2 * 0.01 = 0.02, then max(0.02, 1 * 0.04) = 0.04
    """
    np.testing.assert_allclose(am.holm([0.04, 0.01]), [0.04, 0.02])

def test_bootstrap_p_is_small_for_a_clear_effect_and_large_for_none():
    rng = np.random.default_rng(0) 
    assert am.bootstrap_p(rng.normal(1.0, 0.1, 10_000)) < 0.001
    assert am.bootstrap_p(rng.normal(0.0, 1.0, 10_000)) > 0.5

def test_condition_labels():
    assert am.condition_label("equivariant", False) == "equivariant"
    assert am.condition_label("standard", True) == "augment"
    assert am.condition_label("standard", False) == "standard"