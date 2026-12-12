"""Homogeneous-sphere Lorenz-Mie (Bohren & Huffman BHMIE), vectorized over angle.

Reference for validating the kernel tables; not used in the retrieval itself.
Convention: m = n + ik with k >= 0 for absorption; S11 = (|S1|^2 + |S2|^2)/2,
S12 = (|S2|^2 - |S1|^2)/2, so S12 < 0 in the Rayleigh limit (as in GRASP).
"""
import numpy as np


def mie(x, m, theta_deg):
    """Return qext, qsca and S11, S12 (dimensionless) at the given angles."""
    mu = np.cos(np.deg2rad(np.asarray(theta_deg, float)))
    m = complex(m)
    nstop = int(x + 4.05 * x ** (1.0 / 3.0) + 2.0)
    y = m * x
    nmx = int(max(nstop, abs(y))) + 15
    d = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):
        d[n - 1] = n / y - 1.0 / (d[n] + n / y)

    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    xi1 = complex(psi1, -chi1)
    pi0 = np.zeros_like(mu)
    pi1 = np.ones_like(mu)
    s1 = np.zeros(mu.shape, complex)
    s2 = np.zeros(mu.shape, complex)
    qext = 0.0
    qsca = 0.0
    for n in range(1, nstop + 1):
        psi = (2.0 * n - 1.0) * psi1 / x - psi0
        chi = (2.0 * n - 1.0) * chi1 / x - chi0
        xi = complex(psi, -chi)
        da = d[n] / m + n / x
        db = m * d[n] + n / x
        an = (da * psi - psi1) / (da * xi - xi1)
        bn = (db * psi - psi1) / (db * xi - xi1)
        qext += (2 * n + 1) * (an.real + bn.real)
        qsca += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)
        tau = n * mu * pi1 - (n + 1) * pi0
        fn = (2.0 * n + 1.0) / (n * (n + 1.0))
        s1 += fn * (an * pi1 + bn * tau)
        s2 += fn * (an * tau + bn * pi1)
        pi_next = ((2.0 * n + 1.0) * mu * pi1 - (n + 1.0) * pi0) / n
        pi0, pi1 = pi1, pi_next
        psi0, psi1 = psi1, psi
        chi0, chi1 = chi1, chi
        xi1 = complex(psi1, -chi1)
    qext *= 2.0 / x ** 2
    qsca *= 2.0 / x ** 2
    a1, a2 = np.abs(s1) ** 2, np.abs(s2) ** 2
    return qext, qsca, 0.5 * (a1 + a2), 0.5 * (a2 - a1)


def polydisperse(r_um, dvdlnr, wavelength_um, m, theta_deg):
    """Size-integrated optics for a volume distribution sampled on a fine ln r grid.

    r_um, dvdlnr: radii [um] and dV/dln r [um^3 cm^-3] (trapezoid in ln r).
    Returns b_ext, b_sca [Mm^-1] and X11, X12 [Mm^-1], where
    X_ij = b_sca * F_ij with 0.5 * int(F11 sin) = 1 (the PI-Neph archive's F11).
    """
    r_um = np.asarray(r_um, float)
    lnr = np.log(r_um)
    k = 2.0 * np.pi / wavelength_um
    theta = np.asarray(theta_deg, float)
    ext = np.zeros(r_um.size)
    sca = np.zeros(r_um.size)
    x11 = np.zeros((r_um.size, theta.size))
    x12 = np.zeros((r_um.size, theta.size))
    for i, r in enumerate(r_um):
        qe, qs, s11, s12 = mie(k * r, m, theta)
        vol = 4.0 / 3.0 * np.pi * r ** 3
        area = np.pi * r ** 2
        ext[i] = qe * area / vol
        sca[i] = qs * area / vol
        x11[i] = 4.0 * np.pi * s11 / (k ** 2 * vol)
        x12[i] = 4.0 * np.pi * s12 / (k ** 2 * vol)
    w = np.asarray(dvdlnr, float)
    return (np.trapezoid(ext * w, lnr), np.trapezoid(sca * w, lnr),
            np.trapezoid(x11 * w[:, None], lnr, axis=0),
            np.trapezoid(x12 * w[:, None], lnr, axis=0))
