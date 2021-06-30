#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""
Finds the distribution of compomnent sizes for a degree distribution.

Uses probability generating function methods. We defer the implementation of
the PGFs themesleves to the model class, see model.py. Model exposes the
generating functions G0 and G1, for the degree and excess degree
distributions.

Authors: Jean-Gabriel Young <jean-gabriel.young@uvm.edu>
"""
import numpy as np
import matplotlib.pyplot as plt

def get_H1(x, model):
    """Compute the (evaluated) H1 probability generating function.

    Solves for H1 by iteration of H1(x) = x * G1(H1(x)).
    """
    try:
        iter(x)
    except TypeError:
        x = np.array([x])
    H1 = 0.001 * np.ones(len(x))
    new_H1 = np.zeros(len(x))
    while True:
        new_H1 = x * model.G1(H1)
        if not np.allclose(H1.astype(complex), new_H1.astype(complex), atol=1e-10):
            H1 = new_H1.copy()
        else:
            break
    return new_H1

def get_H0(x, H1, model):
    """Compute the (evaluated) H0 probability generating function.

    Solves directly using H0 = x * G0(H1(x)).
    """
    return x * model.G0(H1)

def get_component_size_dist(model, resolution=1000):
    """Solve for the distribution of component sizes using FFTs."""
    # Sample of the unit circle
    z = np.exp(2 * np.pi * complex(0, 1) * np.arange(resolution) / resolution)
    # Compute the (evaluated) H0 PGF.
    H1 = get_H1(z, model)
    H0 = get_H0(z, H1, model)
    # Extract coefficient with the inverse FFT.
    distribution = np.roll(np.absolute(np.fft.ifft(H0))[::-1], 1)
    norm = np.sum(distribution)
    return distribution


def extract_coefficients(pgf, resolution):
    """Extract the coefficient of a pgf."""
    z = np.exp(2 * np.pi * complex(0, 1) * np.arange(resolution) / resolution)
    distribution = np.roll(np.absolute(np.fft.ifft(pgf(z)))[::-1], 1)
    norm = np.sum(distribution)
    return distribution / norm

