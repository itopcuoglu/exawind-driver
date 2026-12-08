#ifndef EXCHANGERELAXATION_H
#define EXCHANGERELAXATION_H

namespace driver::exchange_relaxation {

//! Fixed relaxation of the values received at fringe points on outer
//! (nonlinear) iterations. Each solver relaxes what it receives, separately
//! for velocity and pressure: with r = x~ - x (received minus the value used
//! after the previous exchange), x <- x + omega r, on every exchange after
//! the step's first (pass >= 1).
inline bool fixed = false;
inline double omega_velocity = 1.0;
inline double omega_pressure = 0.25;

inline bool active() { return fixed; }

} // namespace driver::exchange_relaxation

#endif
