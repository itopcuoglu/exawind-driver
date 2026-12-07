#ifndef EXCHANGERELAXATION_H
#define EXCHANGERELAXATION_H

#include <algorithm>

namespace driver::exchange_relaxation {

//! Aitken relaxation of the values received at fringe points on outer
//! (nonlinear) iterations. Each solver relaxes what it receives, separately
//! for velocity and pressure: with r_k = x~_{k+1} - x_k (received minus the
//! value used on the previous pass), x_{k+1} = x_k + omega_k r_k. The
//! step's first two exchanges are not relaxed (omega = 1): the first carries
//! time-n values, the second the first n+1 values.
inline bool aitken = false;
inline double omega_min = 0.1;
inline double omega_max = 5.0;

//! Fixed relaxation: the same omega on every exchange after the step's first
//! (pass >= 1), one value for velocity and one for pressure.
inline bool fixed = false;
inline double omega_velocity = 1.0;
inline double omega_pressure = 0.25;

inline bool active() { return aitken || fixed; }

//! Aitken update, omega_k = -omega_{k-1} r_{k-1}.(r_k - r_{k-1}) /
//! |r_k - r_{k-1}|^2, from rr = r_k.r_k, rp = r_k.r_{k-1}, pp =
//! r_{k-1}.r_{k-1}; clamped to [omega_min, omega_max].
inline double
aitken_omega(double omega_prev, double rr, double rp, double pp)
{
    const double dd = rr - 2.0 * rp + pp;
    if (!(dd > 0.0)) return omega_prev;
    const double w = -omega_prev * (rp - pp) / dd;
    return std::clamp(w, omega_min, omega_max);
}

} // namespace driver::exchange_relaxation

#endif
