#!/usr/local/bin/python3
# -​*- coding: utf-8 -*​-
# =============================================================================
# =============================================================================
# @author: Antoine Allard <antoine.allard.1@gmail.com>

# This code solves the distribution of the size of small components for the
#   configuration model using as an input a custom degree distribution. The
#   composition of the Probability Generating Functions (pgf) is performed
#   via integration on the complex plane and ifft.

# Original article: M.E.J. Newman et al., Phys. Rev. E 64:026118 (2001)

# =============================================================================
# Packages
import numpy as np


# =============================================================================
# Article's Eq. (2)
def G0(x, pk):
    return np.power(x[np.newaxis].T, pk[:, 0]).dot(pk[:, 1])


# =============================================================================
# Article's Eq. (9)
def G1(x, pk):
    return np.power(x[np.newaxis].T, pk[1:, 0] - 1).dot(
        np.multiply(pk[1:, 1], pk[1:, 0])) / pk[:, 0].dot(pk[:, 1])


# =============================================================================
# Computes the distribution of the size of small components.
def get_small_comp_size_dist(s_max, pk):
    # Sample of the unit circle.
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    # Iterates the article's Eq. (26) to find H1 evaluated at x.
    new_H0 = np.zeros(s_max)
    old_H0 = np.ones(s_max)
    while(not np.allclose(old_H0, new_H0, rtol=1e-08, atol=1e-10)):
        old_H0 = np.copy(new_H0)
        new_H0 = np.multiply(z, G1(old_H0, pk))
    # Computes H0 evaluated at x via the article's Eq. (27).
    H0_at_z = np.multiply(z, G0(new_H0, pk))
    # Returns the distribution of the size of small components.
    return np.absolute(np.fft.ifft(H0_at_z))[::-1]


# =============================================================================
# =============================================================================
if __name__ == "__main__":

    # Loads the degree distribution.
    pk = np.loadtxt("degree_dist.dat")

    # Maximum size of the small components (needs to be large enough to
    #   minimize the effect of aliasing).
    s_max = 100

    # Solves the small component size distribution.
    CompDist = get_small_comp_size_dist(s_max, pk)
    # Writes the distribution to a file.
    with open("small_comp_size_dist.dat", "w") as f:
        # Header.
        f.write("#")
        f.write('{:>14}'.format('Size [s]') + " ")
        f.write('{:>15}'.format('Dist [P(s)]') + " \n")
        for i in range(len(CompDist)):
            f.write('{:>15d}'.format(i + 1) + " ")
            f.write('{:15.5e}'.format(CompDist[i]) + " \n")