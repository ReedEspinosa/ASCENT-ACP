"""Concentric coated sphere: Bohren & Huffman (1983) BHCOAT, extended to S1, S2.

Independent of pymiecoated (Yang 2003 recursions); used to cross-check it.
Upward recurrences as in BHCOAT: valid for the fine-mode sizes used here
(shell size parameter y <~ 30, weakly absorbing shell). Same conventions as
polneph.mie: m = n + ik, S11 = (|S1|^2+|S2|^2)/2, S12 = (|S2|^2-|S1|^2)/2.
"""
import numpy as np


def coated(x, y, m_core, m_shell, theta_deg, tol=1e-8):
    """x = k r_core, y = k r_shell. Returns qext, qsca, S11, S12."""
    mu = np.cos(np.deg2rad(np.asarray(theta_deg, float)))
    m1, m2 = complex(m_core), complex(m_shell)
    x1, x2, y2 = m1 * x, m2 * x, m2 * y
    nstop = int(y + 4.0 * y ** (1.0 / 3.0) + 1.0)
    refrel = m2 / m1
    d0x1 = np.cos(x1) / np.sin(x1)
    d0x2 = np.cos(x2) / np.sin(x2)
    d0y2 = np.cos(y2) / np.sin(y2)
    psi0y, psi1y = np.cos(y), np.sin(y)
    chi0y, chi1y = -np.sin(y), np.cos(y)
    xi1y = psi1y - 1j * chi1y
    chi0y2, chi1y2 = -np.sin(y2), np.cos(y2)
    chi0x2, chi1x2 = -np.sin(x2), np.cos(x2)
    qsca = qext = 0.0
    iflag = False
    pi0 = np.zeros_like(mu)
    pi1 = np.ones_like(mu)
    s1 = np.zeros(mu.shape, complex)
    s2 = np.zeros(mu.shape, complex)
    brack = crack = 0.0
    chipy2 = chiy2 = 0.0
    for n in range(1, nstop + 1):
        psiy = (2 * n - 1) * psi1y / y - psi0y
        chiy = (2 * n - 1) * chi1y / y - chi0y
        xiy = psiy - 1j * chiy
        d1y2 = 1.0 / (n / y2 - d0y2) - n / y2
        if not iflag:
            d1x1 = 1.0 / (n / x1 - d0x1) - n / x1
            d1x2 = 1.0 / (n / x2 - d0x2) - n / x2
            chix2 = (2 * n - 1) * chi1x2 / x2 - chi0x2
            chiy2 = (2 * n - 1) * chi1y2 / y2 - chi0y2
            chipx2 = chi1x2 - n * chix2 / x2
            chipy2 = chi1y2 - n * chiy2 / y2
            ancap = (refrel * d1x1 - d1x2) / (refrel * d1x1 * chix2 - chipx2) / (chix2 * d1x2 - chipx2)
            brack = ancap * (chiy2 * d1y2 - chipy2)
            bncap = (refrel * d1x2 - d1x1) / (refrel * chipx2 - d1x1 * chix2) / (chix2 * d1x2 - chipx2)
            crack = bncap * (chiy2 * d1y2 - chipy2)
            lim = tol * abs(d1y2)
            if (abs(brack * chipy2) <= lim and abs(brack * chiy2) <= tol and abs(crack * chipy2) <= lim
                    and abs(crack * chiy2) <= tol):
                brack = crack = 0.0
                iflag = True
        dnbar = (d1y2 - brack * chipy2) / (1.0 - brack * chiy2)
        gnbar = (d1y2 - crack * chipy2) / (1.0 - crack * chiy2)
        an = ((dnbar / m2 + n / y) * psiy - psi1y) / ((dnbar / m2 + n / y) * xiy - xi1y)
        bn = ((m2 * gnbar + n / y) * psiy - psi1y) / ((m2 * gnbar + n / y) * xiy - xi1y)
        qsca += (2 * n + 1) * (abs(an) ** 2 + abs(bn) ** 2)
        qext += (2 * n + 1) * (an.real + bn.real)
        tau = n * mu * pi1 - (n + 1) * pi0
        fn = (2.0 * n + 1.0) / (n * (n + 1.0))
        s1 += fn * (an * pi1 + bn * tau)
        s2 += fn * (an * tau + bn * pi1)
        pi_next = ((2.0 * n + 1.0) * mu * pi1 - (n + 1.0) * pi0) / n
        pi0, pi1 = pi1, pi_next
        psi0y, psi1y = psi1y, psiy
        chi0y, chi1y = chi1y, chiy
        xi1y = psi1y - 1j * chi1y
        if not iflag:
            chi0x2, chi1x2 = chi1x2, chix2
            chi0y2, chi1y2 = chi1y2, chiy2
            d0x1, d0x2 = d1x1, d1x2
        d0y2 = d1y2
    qsca *= 2.0 / y ** 2
    qext *= 2.0 / y ** 2
    a1, a2 = np.abs(s1) ** 2, np.abs(s2) ** 2
    return qext, qsca, 0.5 * (a1 + a2), 0.5 * (a2 - a1)
