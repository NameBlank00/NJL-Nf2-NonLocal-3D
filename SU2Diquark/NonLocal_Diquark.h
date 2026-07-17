#ifndef __NONLOCAL_DIQUARK_H
#define __NONLOCAL_DIQUARK_H

// Non-local diquark polarization with form factors and complex fugacities.
// Ported verbatim from the SU2-NJL repo (TMQGP/Meson_Polarization.cpp,
// commit 6c4fa78), where these live among ~10k lines of variants. Only the
// self-contained integrate_and_export_Diquark_Test dependency closure is
// ported; shared helpers heaviside()/n() are reused from Meson_Polarization.h.

#include <complex>
#include <string>

typedef std::complex<double> Complex;

double ImPi_D4(
    double a_S, double a_V, double a_D,
    double z, double q,
    double T, double mu, double o, double omega, Complex y1, Complex y2,
    double Lambda_CutOff, double m0, bool include_diag, bool include_mixed);

Complex integrate_and_export_Diquark_Test(
    double a_S, double a_V, double a_D,
    double T, double mu, double o, double omega, Complex y1, Complex y2,
    double m0, double Lambda_CutOff, double Gd, double gamma,
    const std::string &filename,
    double z_min, double z_max, double dz,
    bool include_diag,
    bool include_mixed,
    bool use_KK,
    int ToFile, double q_max);

Complex integrate_and_export_Diquark_Sum(
    double a_S, double a_V, double a_D,
    double T, double mu, double o, double omega,
    Complex y1, Complex y2, Complex y3,
    double m0, double Lambda_CutOff, double Gd, double gamma,
    const std::string &filename,
    double z_min, double z_max, double dz,
    bool include_diag,
    bool include_mixed,
    bool use_KK,
    int ToFile, double q_max);

#endif
