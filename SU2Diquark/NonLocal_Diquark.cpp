// Non-local diquark polarization — ported verbatim from SU2-NJL (student repo,
// commit 6c4fa78, TMQGP/Meson_Polarization.cpp). Do not "improve" numerics here:
// this file must reproduce that repo's results exactly.

#include "NonLocal_Diquark.h"
#include "Meson_Polarization.h"   // heaviside(), n() — identical to Function_Def.cpp in SU2-NJL

#include <cmath>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <chrono>

#include <gsl/gsl_integration.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_interp.h>
#include <gsl/gsl_spline.h>

namespace {

//  Energy E = sqrt(p^2 + m^2)   [Function_Def.cpp]
double Ep_loc(double p, double m)
{
    return sqrt(p*p + m*m);
}

template <typename T> int sgn(T val) {
    if (val < T(0)) return -1;
    if (val > T(0)) return 1;
    return 0;
}

// Form Factors for Non-local Kernels, "a" controls the type of function
double Form2Factor(double a, double x, double Lambda_CutOff) {

    double C = 0.0;

    if ( a == 0 ) {
        C = 1;
    } else if ( a == 1 ) {
        C = heaviside(1 - x/Lambda_CutOff);
    } else if ( a == 2 ) {
        C = 1/(1 + pow(x/Lambda_CutOff,2*10));
    } else if ( a == 3 ) {
        C = 1/(1 + pow(x/Lambda_CutOff,2*5));
    } else if ( a == 4 ) {
        C = 1/(1 + pow(x/Lambda_CutOff,2*3));
    } else if ( a == 5 ) {
        C = 1/(1 + pow(x/Lambda_CutOff,2*2));
    } else if ( a == 6 ) {
        C = std::exp(-std::log(2)*x*x/(Lambda_CutOff*Lambda_CutOff));
    }

    return C;
}

double K(double x, double gamma = 1.0) {
    return gamma/(gamma*gamma + x*x);
}

template<typename Y>
auto n_complex(double x, double T, Y y)
{
    double ex = std::exp(x / T);
    return 1.0 / (ex * y + 1.0);
}

template<typename Y>
auto bose_weight_complex(double x, double T, Y y1, Y y2)
{
    auto yc = (y1*y2);

    double ex = std::exp(std::abs(x) / T);
    auto val = 1.0*sgn(x)/ (ex * yc - 1.0);
    return val;
}

struct IntegrationParams {
    double T, mu, q, omega, m0;
    double a_S, a_V, a_D, Lambda_CutOff;
    bool use_f2_in_K;
    double z, o;
    double gamma;

    // Integration limits
    double x_min, x_max;

    // Current variables
    double p, p2;
    double k;

    // Precomputed p quantities
    double FF_S_p, FF_V_p;
    double m_p, mu_p, E_p;

    // GSL workspaces (allocated once)
    gsl_integration_workspace* workspace_p;
    gsl_integration_workspace* workspace_k;

    bool include_diag;   // (-1,-1) and (+1,+1)
    bool include_mixed;  // (-1,+1) and (+1,-1)

    gsl_integration_workspace* inner_ws;
    double nEp_minus;
    double nEp_plus;

    double shift, shift2;
    double A,B,C,D;
    bool all_positive, all_negative;
    double l;
    double lbar;

    Complex y1, y2;
};

struct z_int_params {
    gsl_spline* spl_phi;
    gsl_interp_accel* acc_phi;
    double q;
    double T;

    double l;
    double lbar;
    Complex y1;
    Complex y2;
};

struct PolarizationKinematicsSym
{
    // p quantities
    double p, p2;
    double m_plus;
    double mu_plus;
    double E_plus;
    double nEp_minus;
    double nEp_plus;

    // (p-q) quantities
    double pq_plus;
    double pq_minus;
    double m_minus;
    double mu_minus;
    double E_minus;

    // geometry
    double FD2;
    double term_geom;
    double prefactor;

    bool valid;

    PolarizationKinematicsSym(const IntegrationParams& par,
                      double p_,
                      double k)
    {
        p  = p_;
        p2 = p*p;

        const double q   = par.q;
        const double q2  = q*q;
        const double pq  = p*q;

        const double arg_plus =
            p2 + 0.25*q2 + pq*k;

        const double arg_minus =
            p2 + 0.25*q2 - pq*k;

        const double Lambda = par.Lambda_CutOff;

        const double FF_S_plus =
            Form2Factor(par.a_S, sqrt(arg_plus), Lambda);

        const double FF_V_plus =
            Form2Factor(par.a_V, sqrt(arg_plus), Lambda);

        const double FF_S_minus =
            Form2Factor(par.a_S, sqrt(arg_minus), Lambda);

        const double FF_V_minus =
            Form2Factor(par.a_V, sqrt(arg_minus), Lambda);

        m_plus  = par.m0 + par.o * FF_S_plus;
        mu_plus = par.mu - par.omega * FF_V_plus;
        E_plus = Ep_loc(sqrt(arg_plus),m_plus);

        m_minus  = par.m0 + par.o * FF_S_minus;
        mu_minus = par.mu - par.omega * FF_V_minus;
        E_minus = Ep_loc(sqrt(arg_minus),m_minus);


        valid = true;


        const double FD =
            Form2Factor(par.a_D,
                        p,
                        Lambda);

        FD2 = FD*FD;

        prefactor =
            (1.0/(M_PI*M_PI))*p2;

        term_geom =
            (p2 - q*q/4 + m_plus*m_minus)
            /(E_plus*E_minus);
    }
};

inline double inner_integrand_Im_Diquark4(double k,
                                         void *void_params)
{
    IntegrationParams* par =
        static_cast<IntegrationParams*>(void_params);

    PolarizationKinematicsSym kep(*par, par->p, k);

    if (!kep.valid)
        return 0.0;

    const double z = par->z;
    const double T = par->T;

    const double eps = 1e-8;

    double G = 1e-7;
    double sum = 0.0;

    auto add_term =
    [&](auto n1,
        auto n2,
        double geom,
        double f2)
    {
        const auto val =
            kep.FD2 * geom * (n1 - n2);

        sum += 0.5*kep.prefactor * ( std::imag(val) * f2/(f2*f2 + G*G) + std::real(val) * K(f2,1e-2) );
    };


    if (par->include_diag) //mu - i A4
    {
        add_term(   n_complex(-kep.E_plus + kep.mu_plus, T, 1.0/(par->y1)) + n_complex(-kep.E_plus + kep.mu_plus, T, 1.0/(par->y2)),
                    n_complex(-kep.E_minus - kep.mu_minus, T, par->y2) + n_complex(-kep.E_minus - kep.mu_minus, T, par->y1),
            1.0 - kep.term_geom,
            z + kep.mu_plus + kep.mu_minus
              - kep.E_plus + kep.E_minus); //--

        add_term(   n_complex(kep.E_plus + kep.mu_plus, T, 1.0/(par->y1)) + n_complex(kep.E_plus + kep.mu_plus, T, 1.0/(par->y2)),
                    n_complex(kep.E_minus - kep.mu_minus, T, par->y2) + n_complex(kep.E_minus - kep.mu_minus, T, par->y1),
            1.0 - kep.term_geom,
            z + kep.mu_plus + kep.mu_minus
              + kep.E_plus - kep.E_minus);//++
    }

    if (par->include_mixed)
    {
        add_term(   n_complex(-kep.E_plus + kep.mu_plus, T, 1.0/(par->y1)) + n_complex(-kep.E_plus + kep.mu_plus, T, 1.0/(par->y2)),
                    n_complex(kep.E_minus - kep.mu_minus, T, par->y2) + n_complex(kep.E_minus - kep.mu_minus, T, par->y1),
            1.0 + kep.term_geom,
            z + kep.mu_plus + kep.mu_minus
              - kep.E_plus - kep.E_minus);//-+

        add_term(   n_complex(kep.E_plus + kep.mu_plus, T, 1.0/(par->y1)) + n_complex(kep.E_plus + kep.mu_plus, T, 1.0/(par->y2)),
                    n_complex(-kep.E_minus - kep.mu_minus, T, par->y2) + n_complex(-kep.E_minus - kep.mu_minus, T, par->y1),
            1.0 + kep.term_geom,
            z + kep.mu_plus + kep.mu_minus
              + kep.E_plus + kep.E_minus);//+-
    }

    return sum;
}

//--------------------------------------------------
// Outer integrands
//--------------------------------------------------

double outer_integrand_Im_Diquark4(double p, void *void_params)
{
    IntegrationParams* par = static_cast<IntegrationParams*>(void_params);
    par->p = p;

    gsl_function Fk;
    Fk.function = inner_integrand_Im_Diquark4;
    Fk.params   = par;

    double result = 0.0;
    double err    = 0.0;

    gsl_integration_qag(
        &Fk,
        -1.0, 1.0,
        1e-5, 1e-5,
        200,
        GSL_INTEG_GAUSS15,
        par->inner_ws,
        &result,
        &err
    );

    return result;
}

//--------------------------------------------------
// Top-level integration
//--------------------------------------------------

void integrate_function_Diquark4(
    double T, double mu,
    double x_min, double x_max,
    double q, double omega,
    double m0,
    double a_S, double a_V, double a_D,
    double Lambda_CutOff,
    double z, double o,
    double &ImPi,
    double &RePi,
    double include_diag,
    double include_mixed,
    bool use_KK,
    Complex y1, Complex y2)
{
    gsl_set_error_handler_off();

    IntegrationParams params;

    // basic parameters
    params.T            = T;
    params.mu           = mu;
    params.q            = q;
    params.omega        = omega;
    params.m0           = m0;
    params.a_S          = a_S;
    params.a_V          = a_V;
    params.a_D          = a_D;
    params.Lambda_CutOff= Lambda_CutOff;
    params.z            = z;
    params.o            = o;
    params.y1           = y1;
    params.y2           = y2;

    params.include_diag  = include_diag;
    params.include_mixed = include_mixed;

    params.inner_ws = gsl_integration_workspace_alloc(1000);


    gsl_function Fim;

    Fim.function = outer_integrand_Im_Diquark4;
    Fim.params   = &params;

    gsl_integration_workspace* workspace =
        gsl_integration_workspace_alloc(5000);

    double err = 0.0;

    // Imaginary part
    gsl_integration_qag(
        &Fim,
        x_min, x_max,
        1e-5, 1e-5,
        200,
        GSL_INTEG_GAUSS61,
        workspace,
        &ImPi,
        &err
    );

    gsl_integration_workspace_free(workspace);
    gsl_integration_workspace_free(params.inner_ws);
}

double z_integrand_Real(double z, void* p_void)
{
    auto* p = static_cast<z_int_params*>(p_void);

    double z_eval = std::min(std::max(z,
                                      p->spl_phi->x[0]),
                             p->spl_phi->x[p->spl_phi->size - 1]);

    double phi = gsl_spline_eval(p->spl_phi, z_eval, p->acc_phi);
    if (!std::isfinite(phi)) return 0.0;

    auto bose = bose_weight_complex(z_eval, p->T, p->y1, p->y2);

    double w = std::real(bose);

    if (!std::isfinite(w)) return 0.0;

    const double PHI_MAX = 1e3;
    const double W_MAX   = 1e10;

    if (std::fabs(phi) > PHI_MAX) return 0.0;
    if (std::fabs(w)   > W_MAX)   return 0.0;

    return phi * p->q * p->q * w;
}

double z_integrand_Imag(double z, void* p_void)
{
    auto* p = static_cast<z_int_params*>(p_void);

    double z_eval = std::min(std::max(z,
                                      p->spl_phi->x[0]),
                             p->spl_phi->x[p->spl_phi->size - 1]);

    double phi = gsl_spline_eval(p->spl_phi, z_eval, p->acc_phi);
    if (!std::isfinite(phi)) return 0.0;

    auto bose = 1.0*sgn(z_eval)*bose_weight_complex(sgn(z_eval)*z_eval, p->T, p->y1, p->y2);

    double w = std::imag(bose);

    if (!std::isfinite(w)) return 0.0;

    const double PHI_MAX = 1e3;
    const double W_MAX   = 1e10;

    if (std::fabs(phi) > PHI_MAX) return 0.0;
    if (std::fabs(w)   > W_MAX)   return 0.0;

    return phi * p->q * p->q * w;
}

} // anonymous namespace

double ImPi_D4(
    double a_S, double a_V, double a_D,
    double z, double q,
    double T, double mu, double o, double omega, Complex y1, Complex y2,
    double Lambda_CutOff, double m0, bool include_diag, bool include_mixed)
{
    double ImPi = 0.0;
    double RePi = 0.0;


    double x_min = 0.0;
    double x_max = 10000.0;

    integrate_function_Diquark4(
        T, mu,
        x_min, x_max,
        q, omega,
        m0,
        a_S, a_V, a_D,
        Lambda_CutOff,
        z, o,
        ImPi, RePi,
        include_diag,
        include_mixed,
        /* use_KK */ true,
        y1, y2
    );

    return ImPi;
}

Complex integrate_and_export_Diquark_Test(
    double a_S, double a_V, double a_D,
    double T, double mu, double o, double omega, Complex y1, Complex y2,
    double m0, double Lambda_CutOff, double Gd, double gamma,
    const std::string &filename,
    double z_min, double z_max, double dz,
    bool include_diag,
    bool include_mixed,
    bool use_KK,
    int ToFile, double q_max)
{
    if (!ToFile) {
        std::cout << "[INFO] Export disabled.\n";
        return 0.0;
    }

    using clock_type = std::chrono::high_resolution_clock;

    std::ofstream fout_raw   (filename + "_raw.csv");
    std::ofstream fout_interp(filename + "_interp.csv");
    std::ofstream fout_qinterp(filename + "_qinterp.csv");

    // --------------------------------------------------------------
    // Interpolation grid in z
    // --------------------------------------------------------------
    double dz_interp = dz / 50.0;
    std::vector<double> z_interp;
    for (double z = z_min; z <= z_max + 1e-12; z += dz_interp)
        z_interp.push_back(z);
    int Nz_interp = static_cast<int>(z_interp.size());

    // --------------------------------------------------------------
    // Adaptive q-grid
    // --------------------------------------------------------------
    double dq_q = 50.0;
    double q1 = 1000.0, q2 = 2000.0, q3 = q_max;

    std::vector<double> q_grid;

    for (double q = 0.0; q <= q1 + 1e-12; q += dq_q)
        q_grid.push_back(q);

    for (double q = q1 + 2*dq_q; q <= q2 + 1e-12; q += 2*dq_q)
        q_grid.push_back(q);

    for (double q = q2 + 6*dq_q; q <= q3 + 1e-12; q += 4*dq_q)
        q_grid.push_back(q);

    int Nq = static_cast<int>(q_grid.size());
    std::vector<double> V_qw_list(Nq, 0.0);
    std::vector<double> Vq_imag_list(Nq, 0.0);

    // ==============================================================
    // PARALLEL q LOOP
    // ==============================================================
#pragma omp parallel for schedule(dynamic,1)
    for (int iq = 0; iq < Nq; iq++)
    {
        double q = q_grid[iq];
std::vector<double> z_raw;

double dz_far = 2.0*dz;
double dz_coarse = dz;
double dz_fine   = dz / 5.0;
double window    = 1000.0;

// refinement regions
double zp1 = q - window - mu;
double zp2 = q + window - mu;
double zm1 = -q - window - mu;
double zm2 = -q + window - mu;


// outer regions (2*window)
double zp1_far =  q - 2.0*window - mu;
double zp2_far =  q + 2.0*window - mu;
double zm1_far = -q - 2.0*window - mu;
double zm2_far = -q + 2.0*window - mu;

auto step_for = [&](double z)
{
    // Fine region
    if ((z >= zp1 && z <= zp2) ||
        (z >= zm1 && z <= zm2))
        return dz_fine;

    // Intermediate region
    if ((z >= zp1_far && z <= zp2_far) ||
        (z >= zm1_far && z <= zm2_far))
        return dz_coarse;

    // Far away
    return dz_far;
};

// build monotonic grid properly (NO duplication)
double z_start = z_min;

z_raw.push_back(z_start);

while (z_raw.back() < z_max)
{
    double z = z_raw.back();

    double h = step_for(z);

    double z_next = z + h;

    if (z_next > z_max) z_next = z_max;

    // avoid duplicates
    if (std::fabs(z_next - z_raw.back()) > 1e-12)
        z_raw.push_back(z_next);
}

int Nz_raw = (int)z_raw.size();

        // ---------------------------- RAW ImPi ----------------------------
        std::vector<double> Im_raw(Nz_raw);

        for (int iz = 0; iz < Nz_raw; iz++) {
            double z0 = z_raw[iz];
            double ImPi = 0.0, Re_tmp = 0.0;

            if (std::fabs(z0) > 1e-14) {
                integrate_function_Diquark4(
                    T, mu,
                    0.0, 10000.0,
                    q, omega, m0,
                    a_S, a_V, a_D, Lambda_CutOff,
                    z0, o,
                    ImPi, Re_tmp,
                    include_diag, include_mixed,
                    true,
                    y1, y2
                );
            }

            Im_raw[iz] = ImPi;
        }

        // ---------------------------- Sort & clean ----------------------------
        std::vector<std::pair<double,double>> P;
        P.reserve(Nz_raw);
        for (int i = 0; i < Nz_raw; i++)
            P.emplace_back(z_raw[i], Im_raw[i]);

        std::sort(P.begin(), P.end(),
                  [](auto &a, auto &b){ return a.first < b.first; });

        std::vector<double> z_clean, Im_clean;
        z_clean.reserve(Nz_raw);
        Im_clean.reserve(Nz_raw);

        for (int i = 0; i < Nz_raw; i++) {
            if (i == 0 || std::fabs(P[i].first - P[i-1].first) > 1e-12) {
                z_clean.push_back(P[i].first);
                Im_clean.push_back(P[i].second);
            }
        }

// =============================================================
// 5-POINT LOCAL REFINEMENT AROUND PEAK BRACKETS
// =============================================================

auto insert_points = [&](double zL, double zR)
{
    const int N = 10;

    for (int k = 1; k <= N; k++)
    {
        double t = double(k) / double(N + 1);
        double z = zL + t * (zR - zL);

        double ImPi = 0.0, ReTmp = 0.0;

        if (std::fabs(z) > 1e-14)
        {
            integrate_function_Diquark4(
                T, mu,
                0.0, 10000.0,
                q, omega, m0,
                a_S, a_V, a_D,
                Lambda_CutOff,
                z, o,
                ImPi, ReTmp,
                include_diag,
                include_mixed,
                true,
                y1, y2
            );
        }

        z_clean.push_back(z);
        Im_clean.push_back(ImPi);
    }
};

// =============================================================
// FIND PEAK BRACKETS
// =============================================================
int i_pos = -1, i_neg = -1;
double max_pos = -1.0; // Started at -1 to ensure any zero/positive amplitude captures
double max_neg = -1.0;

for (int i = 1; i < (int)z_clean.size() - 1; i++)
{
    double a = std::abs(Im_clean[i]);

    if (z_clean[i] >= 0.0 && a > max_pos)
    {
        max_pos = a;
        i_pos = i;
    }

    if (z_clean[i] <= 0.0 && a > max_neg)
    {
        max_neg = a;
        i_neg = i;
    }
}

// =============================================================
// INSERT REFINEMENT POINTS
// =============================================================
if (i_pos > 0 && i_pos < (int)z_clean.size() - 1)
{
    insert_points(z_clean[i_pos - 1], z_clean[i_pos + 1]);
}

if (i_neg > 0 && i_neg < (int)z_clean.size() - 1)
{
    // Important: check that we don't accidentally duplicate if i_pos and i_neg overlap
    insert_points(z_clean[i_neg - 1], z_clean[i_neg + 1]);
}

// =============================================================
// HARD FINAL CLEAN (Crucial Step)
// =============================================================
std::vector<std::pair<double,double>> F;
F.reserve(z_clean.size());

for (size_t i = 0; i < z_clean.size(); i++)
{
    double z = z_clean[i];
    double v = Im_clean[i];

    if (!std::isfinite(z) || !std::isfinite(v))
        continue;

    F.emplace_back(z, v);
}

// SORT everything so the newly inserted peak points are in the right position
std::sort(F.begin(), F.end(),
          [](auto &a, auto &b)
          {
              return a.first < b.first;
          });

// STRICT DEDUP + MERGE
std::vector<double> z_final;
std::vector<double> v_final;
z_final.reserve(F.size());
v_final.reserve(F.size());

const double tol = 1e-10;

for (size_t i = 0; i < F.size(); i++)
{
    // Skip duplicate entries within tolerance
    if (i > 0 && std::fabs(F[i].first - F[i-1].first) < tol)
        continue;

    if (!z_final.empty() && std::fabs(F[i].first - z_final.back()) < tol)
    {
        v_final.back() = 0.5 * (v_final.back() + F[i].second);
        continue;
    }

    z_final.push_back(F[i].first);
    v_final.push_back(F[i].second);
}



    // NOW SAFE ALIAS
z_clean = z_final;
Im_clean = v_final;

// ---------------------------- EXPORT RAW (NOW SORTED AND CLEAN) ----------------------------
#pragma omp critical
        {
            // Changed from z_clean to z_final to output the correct, ordered, refined grid
            for (size_t i = 0; i < z_final.size(); i++)
                fout_raw << q << "," << z_final[i] << "," << v_final[i] << ",0\n";
        }

// ---------------------------- Steffen spline for ImPi ----------------------------
        gsl_interp_accel* acc = gsl_interp_accel_alloc();

        // FIX: Allocate the spline using z_final.size() instead of z_clean.size()!
        gsl_spline* spl = gsl_spline_alloc(gsl_interp_steffen, z_final.size());

        // This will now initialize without throwing out-of-bounds or sorting errors
        gsl_spline_init(spl, z_final.data(), v_final.data(), z_final.size());

        std::vector<double> phi_list (Nz_interp);
        std::vector<Complex> phiw_list(Nz_interp);

        const double eps = 1e-9;

        // ---------------------------- MAIN z LOOP ----------------------------
        for (int iz = 0; iz < Nz_interp; iz++) {
            double z_eval = std::min(std::max(z_interp[iz], z_clean.front()), z_clean.back());
            double Im_int = gsl_spline_eval(spl, z_eval, acc);

            double ReKK = 0.0;
            for (size_t j = 0; j + 1 < z_clean.size(); j++) {
                double z1 = z_clean[j], z2 = z_clean[j+1];
                double Im1 = Im_clean[j], Im2 = Im_clean[j+1];
                double dzl = z2 - z1;
                double m = (Im2 - Im1) / dzl;
                double b = Im1;

                double z_safe = z_eval;
                if (std::fabs(z_safe - z1) < eps) z_safe += eps;
                if (std::fabs(z_safe - z2) < eps) z_safe += eps;

                ReKK += m * dzl +
                        (b + m * (z_safe - z1)) *
                        std::log(std::fabs((z2 - z_safe) / (z1 - z_safe)));
            }
            ReKK /= M_PI;

            double phi  = 0.0;
            Complex phiw = 0.0;
            if (std::fabs(z_interp[iz]) > 1e-12) {
                phi  = -std::atan2(-Im_int, 1.0/(2.0*Gd) - ReKK);

                auto bose = bose_weight_complex(z_interp[iz], T, y1, y2);
                phiw = phi * q*q * bose;

            }

            phi_list [iz] = phi;
            phiw_list[iz] = phiw;

#pragma omp critical
            fout_interp << q << "," << z_interp[iz] << ","
                        << Im_int << "," << ReKK << ","
                        << phi << "," << std::real(phiw) << "," << std::imag(phiw) << "," << phiw << "\n";
        }

        // ---------------------------- Spline for phi(z) ----------------------------
        gsl_interp_accel* acc_phi = gsl_interp_accel_alloc();
        gsl_spline* spl_phi = gsl_spline_alloc(gsl_interp_steffen, Nz_interp);
        gsl_spline_init(spl_phi, z_interp.data(), phi_list.data(), Nz_interp);

        // ---------------------------- Direct z integration with Bose factor ----------------------------
        z_int_params zp{spl_phi, acc_phi, q, T, 0, 0, y1, y2};

        gsl_function Fz;
        Fz.function = &z_integrand_Real;
        Fz.params   = &zp;

        gsl_integration_workspace* wz = gsl_integration_workspace_alloc(1000);
        double V_qw = 0.0, err = 0.0;


        int status = gsl_integration_qag(
            &Fz,
            z_interp.front(), z_interp.back(),
            1e-10, 1e-8,
            1000, GSL_INTEG_GAUSS61,
            wz, &V_qw, &err
        );

        z_int_params zp_imag{spl_phi, acc_phi, q, T, 0, 0, y1, y2};

        gsl_function Fz_imag;
        Fz_imag.function = &z_integrand_Imag;
        Fz_imag.params   = &zp_imag;

        gsl_integration_workspace* wz_imag = gsl_integration_workspace_alloc(1000);

        double V_qw_imag = 0.0;
        double err_imag  = 0.0;

        gsl_integration_qag(
            &Fz_imag,
            z_interp.front(), z_interp.back(),
            1e-10, 1e-8,
            1000, GSL_INTEG_GAUSS61,
            wz_imag, &V_qw_imag, &err_imag
        );


// normal case
gsl_integration_workspace_free(wz);
gsl_integration_workspace_free(wz_imag);
gsl_spline_free(spl_phi);
gsl_interp_accel_free(acc_phi);
gsl_spline_free(spl);
gsl_interp_accel_free(acc);

V_qw_list[iq] = V_qw;
Vq_imag_list[iq] = V_qw_imag;


    }//purple THIS ENDS PARALLEL IN q

    // ==============================================================
    // FINAL q INTEGRATION + EXPORT (AKIMA) — REAL
    // ==============================================================
gsl_interp_accel* acc_q = gsl_interp_accel_alloc();
gsl_spline* spl_q = gsl_spline_alloc(gsl_interp_akima, Nq);
gsl_spline_init(spl_q, q_grid.data(), V_qw_list.data(), Nq);

// imaginary spline
gsl_interp_accel* acc_q_i = gsl_interp_accel_alloc();
gsl_spline* spl_q_i = gsl_spline_alloc(gsl_interp_akima, Nq);
gsl_spline_init(spl_q_i, q_grid.data(), Vq_imag_list.data(), Nq);

double dq_interp = dq_q * 0.25;

// export BOTH on SAME LINE
for (double q = q_grid.front(); q <= q_grid.back(); q += dq_interp)
{
    double v_r = gsl_spline_eval(spl_q, q, acc_q);
    double v_i = gsl_spline_eval(spl_q_i, q, acc_q_i);

    fout_qinterp << q << ","
                 << v_r << ","
                 << v_i << "\n";
}

// integrals
double V_total_real = gsl_spline_eval_integ(
    spl_q, q_grid.front(), q_grid.back(), acc_q);

double V_total_imag = gsl_spline_eval_integ(
    spl_q_i, q_grid.front(), q_grid.back(), acc_q_i);

// cleanup
gsl_spline_free(spl_q);
gsl_interp_accel_free(acc_q);

gsl_spline_free(spl_q_i);
gsl_interp_accel_free(acc_q_i);

    return (1.0 / (4.0 * M_PI * M_PI * M_PI)) * Complex(V_total_real, V_total_imag);
}//yellow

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
    int ToFile, double q_max)
{
    Complex V12 = integrate_and_export_Diquark_Test(
        a_S,a_V,a_D,T,mu,o,omega,
        y1,y2,
        m0,Lambda_CutOff,Gd,gamma,
        filename + "_12",
        z_min,z_max,dz,
        include_diag,include_mixed,use_KK,ToFile, q_max
    );

        std::cout << "V12 Value :" << V12;

    Complex V13 = integrate_and_export_Diquark_Test(
        a_S,a_V,a_D,T,mu,o,omega,
        y1,y3,
        m0,Lambda_CutOff,Gd,gamma,
        filename + "_13",
        z_min,z_max,dz,
        include_diag,include_mixed,use_KK,ToFile, q_max
    );

        std::cout << "V13 Value :" << V13;

    Complex V23 = integrate_and_export_Diquark_Test(
        a_S,a_V,a_D,T,mu,o,omega,
        y2,y3,
        m0,Lambda_CutOff,Gd,gamma,
        filename + "_23",
        z_min,z_max,dz,
        include_diag,include_mixed,use_KK,ToFile, q_max
    );

        std::cout << "V23 Value :" << V23;

    return V12 + V13 + V23;
}
