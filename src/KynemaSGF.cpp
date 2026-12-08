#include "KynemaSGF.h"
#include "ExchangeRelaxation.h"
#include "src/incflo.H"
#include "src/CFDSim.H"
#include "src/core/SimTime.H"
#include "src/core/FieldRepo.H"
#include "src/core/field_ops.H"
#include "src/utilities/console_io.H"
#include "AMReX.H"
#include "AMReX_ParmParse.H"
#include <cmath>
#include <fstream>
#include <iomanip>

#include "tioga.h"

namespace driver {

void KynemaSGF::initialize(
    MPI_Comm comm, const std::string& inpfile, std::ofstream& out)
{
    int argc = 2;
    char** argv = new char*[argc];

    const char* exename = "kynema_sgf";
    argv[0] = const_cast<char*>(exename);
    argv[1] = const_cast<char*>(inpfile.c_str());

    amrex::Initialize(
        argc, argv, true, comm,
        []() {
            amrex::ParmParse pp("amrex");
            // Set the defaults so that we throw an exception instead of
            // attempting to generate backtrace files. However, if the user has
            // explicitly set these options in their input files respect those
            // settings.
            if (!pp.contains("throw_exception")) pp.add("throw_exception", 1);
            if (!pp.contains("signal_handling")) pp.add("signal_handling", 0);
        },
        out, out);

    kynema_sgf::io::print_banner(comm, amrex::OutStream());

    delete[] argv;
}

void KynemaSGF::finalize() { amrex::Finalize(); }

KynemaSGF::KynemaSGF(
    const std::vector<std::string>& cell_vars,
    const std::vector<std::string>& node_vars,
    TIOGA::tioga& tg)
    : m_incflo()
    , m_tgiface(m_incflo.sim(), tg)
    , m_cell_vars(cell_vars)
    , m_node_vars(node_vars)
    , m_comm(amrex::ParallelContext::CommunicatorSub())
{
    m_incflo.sim().activate_overset();
}

KynemaSGF::~KynemaSGF() = default;

void KynemaSGF::init_prolog(bool)
{
    m_incflo.init_mesh();
    m_incflo.init_kynema_sgf_modules();
}

void KynemaSGF::init_epilog() {}

void KynemaSGF::prepare_solver_prolog() {}

void KynemaSGF::prepare_solver_epilog()
{
    m_incflo.prepare_for_time_integration();
}

KynemaSGF::LaterPassPressure KynemaSGF::s_later_pass_pressure =
    KynemaSGF::LaterPassPressure::Received;

bool KynemaSGF::s_pressure_time_levels = false;
bool KynemaSGF::s_log_exchange = false;
bool KynemaSGF::s_log_divergence = false;
bool KynemaSGF::s_ptl_first_pass = true;

void KynemaSGF::pre_advance_stage0(size_t inonlin)
{
    m_inonlin = inonlin;
    if (inonlin < 1) m_exchanges_in_step = 0;
    if (inonlin < 1) {
        ++m_log_step;
        m_log_pass = 0;
        ++m_div_step;
        m_div_pass = 0;
    }
    if (inonlin < 1) {
        m_incflo.sim().time().new_timestep();
        m_incflo.regrid_and_update();
        m_incflo.compute_dt();
    }
}

void KynemaSGF::pre_advance_stage1(size_t inonlin)
{
    if (inonlin < 1) {
        m_incflo.pre_advance_stage1();
    }
}

void KynemaSGF::pre_advance_stage2(size_t inonlin)
{
    if (inonlin < 1) m_incflo.pre_advance_stage2();
}

double KynemaSGF::get_time() { return m_incflo.time().new_time(); }

double KynemaSGF::get_timestep_size() { return m_incflo.time().delta_t(); }

void KynemaSGF::set_timestep_size(const double dt)
{
    m_incflo.sim().time().delta_t() = dt;
}

bool KynemaSGF::is_fixed_timestep_size()
{
    return (!m_incflo.sim().time().adaptive_timestep());
}

void KynemaSGF::advance_timestep(size_t inonlin)
{
    m_incflo.do_advance(inonlin);
}

void KynemaSGF::post_advance() { m_incflo.post_advance_work(); }

void KynemaSGF::pre_overset_conn_work() { m_tgiface.pre_overset_conn_work(); }

void KynemaSGF::post_overset_conn_work() { m_tgiface.post_overset_conn_work(); }

void KynemaSGF::register_solution()
{
    m_tgiface.register_solution(m_cell_vars, m_node_vars);
}

void KynemaSGF::update_solution()
{
    update_solution_received();
    if (s_log_divergence) log_fringe_divergence();
}

void KynemaSGF::log_fringe_divergence()
{
    // Nodal divergence of the cell velocity (the nodal projection's right-hand
    // side, without 1/dt) at field nodes (iblank_node == 1) whose eight
    // cells are field or fringe cells: "near" if any of them is a fringe cell
    // (iblank_cell == -1), "far" otherwise. Level 0; nodes next to holes or
    // non-periodic domain boundaries are skipped.
    auto& repo = m_incflo.repo();
    const auto& geom = repo.mesh().Geom(0);
    const auto period = geom.periodicity();
    const auto& vel = repo.get_field("velocity")(0);
    const auto& ibc = repo.get_int_field("iblank_cell")(0);
    const auto& ibn = repo.get_int_field("iblank_node")(0);
    amrex::MultiFab u(vel.boxArray(), vel.DistributionMap(), AMREX_SPACEDIM, 1);
    u.setVal(0.0);
    amrex::MultiFab::Copy(u, vel, 0, 0, AMREX_SPACEDIM, 0);
    u.FillBoundary(period);
    amrex::iMultiFab ic(ibc.boxArray(), ibc.DistributionMap(), 1, 1);
    ic.setVal(0); // outside the domain: treated as a hole, node skipped
    amrex::iMultiFab::Copy(ic, ibc, 0, 0, 1, 0);
    ic.FillBoundary(period);
    const auto& nba = ibn.boxArray();
    const auto& ndm = ibn.DistributionMap();
    amrex::MultiFab dn(nba, ndm, 1, 0), df(nba, ndm, 1, 0), cn(nba, ndm, 1, 0),
        cf(nba, ndm, 1, 0);
    const auto dxi = geom.InvCellSizeArray();
    const auto& ua = u.const_arrays();
    const auto& ica = ic.const_arrays();
    const auto& ina = ibn.const_arrays();
    const auto& dna = dn.arrays();
    const auto& dfa = df.arrays();
    const auto& cna = cn.arrays();
    const auto& cfa = cf.arrays();
    amrex::ParallelFor(
        dn, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            dna[nbx](i, j, k) = dfa[nbx](i, j, k) = 0.0;
            cna[nbx](i, j, k) = cfa[nbx](i, j, k) = 0.0;
            if (ina[nbx](i, j, k) != 1) return;
            bool fringe = false;
            for (int kk = k - 1; kk <= k; ++kk) {
                for (int jj = j - 1; jj <= j; ++jj) {
                    for (int ii = i - 1; ii <= i; ++ii) {
                        const int b = ica[nbx](ii, jj, kk);
                        if (b == 0) return;
                        fringe = fringe || (b == -1);
                    }
                }
            }
            const auto& v = ua[nbx];
            amrex::Real d = 0.0;
            for (int a = 0; a <= 1; ++a) {
                for (int b = 0; b <= 1; ++b) {
                    d += 0.25 * dxi[0] *
                         (v(i, j - a, k - b, 0) - v(i - 1, j - a, k - b, 0));
                    d += 0.25 * dxi[1] *
                         (v(i - a, j, k - b, 1) - v(i - a, j - 1, k - b, 1));
                    d += 0.25 * dxi[2] *
                         (v(i - a, j - b, k, 2) - v(i - a, j - b, k - 1, 2));
                }
            }
            if (fringe) {
                dna[nbx](i, j, k) = d;
                cna[nbx](i, j, k) = 1.0;
            } else {
                dfa[nbx](i, j, k) = d;
                cfa[nbx](i, j, k) = 1.0;
            }
        });
    amrex::Gpu::streamSynchronize();
    const double nn = cn.sum_unique(0, false, period);
    const double nf = cf.sum_unique(0, false, period);
    const double rn = dn.norm2(0, period);
    const double rf = df.norm2(0, period);
    const double mn = dn.norm0(0);
    const double mf = df.norm0(0);
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::ofstream out("divergence_sgf.log", std::ios::app);
        if (m_div_step <= 1 && m_div_pass == 0) {
            out << "# step pass near_rms near_max n_near far_rms far_max "
                   "n_far\n";
        }
        out << std::setprecision(6) << std::scientific << m_div_step << " "
            << m_div_pass << " " << (nn > 0 ? rn / std::sqrt(nn) : 0.0) << " "
            << mn << " " << static_cast<long>(nn) << " "
            << (nf > 0 ? rf / std::sqrt(nf) : 0.0) << " " << mf << " "
            << static_cast<long>(nf) << "\n";
    }
    ++m_div_pass;
}

void KynemaSGF::update_solution_received()
{
    if (s_pressure_time_levels) {
        m_tgiface.update_solution();
        if (s_log_exchange || exchange_relaxation::active()) log_exchange_change();
        pressure_time_levels_update();
        return;
    }

    if (s_later_pass_pressure == LaterPassPressure::Received ||
        m_inonlin < 1) {
        m_tgiface.update_solution();
        if (s_log_exchange || exchange_relaxation::active()) log_exchange_change();
        return;
    }

    // Before this exchange, SGF's fringe pressure holds the value from the
    // step's first exchange (UGF p^n; masked nodes are not changed by the
    // projection), and the exchange brings UGF's latest p^{n+1}. Non-fringe
    // values are the same before and after, so combining whole fields only
    // changes the fringe.
    auto& p = m_incflo.repo().get_field("p");
    const int ncomp = p.num_comp();
    auto p_saved = m_incflo.repo().create_scratch_field(
        ncomp, p.num_grow()[0], kynema_sgf::FieldLoc::NODE);
    kynema_sgf::field_ops::copy(*p_saved, p, 0, 0, ncomp, p.num_grow());
    m_tgiface.update_solution();
        if (s_log_exchange || exchange_relaxation::active()) log_exchange_change();
    if (s_later_pass_pressure == LaterPassPressure::First) {
        kynema_sgf::field_ops::copy(p, *p_saved, 0, 0, ncomp, p.num_grow());
    } else {
        // Time-centred fringe pressure, 0.5 (p^n + p^{n+1})
        kynema_sgf::field_ops::lincomb(
            p, 0.5, *p_saved, 0, 0.5, p, 0, 0, ncomp, p.num_grow());
    }
}

void KynemaSGF::log_exchange_change()
{
    // Called right after TIOGA writes received values into the fringe, before
    // any time-level rule changes them. The residual r is the received value
    // minus the value used after the previous exchange: on pass 0 that is the
    // last pass of the previous step (the step-to-step change), on later
    // passes the previous pass of this step (the change per outer iteration).
    // With Aitken relaxation the fringe value used is prev + omega r (see
    // ExchangeRelaxation.h); the log records r and omega.
    namespace er = exchange_relaxation;
    auto& repo = m_incflo.repo();
    const int nlevels = repo.num_active_levels();
    struct Item
    {
        const char* name;
        kynema_sgf::Field& fld;
        const kynema_sgf::IntField& ib;
        std::vector<std::unique_ptr<amrex::MultiFab>>& prev;
        std::vector<std::unique_ptr<amrex::MultiFab>>& res;
        RelaxState& st;
    };
    Item items[] = {
        {"velocity", repo.get_field("velocity"),
         repo.get_int_field("iblank_cell"), m_log_prev_vel, m_relax_res_vel,
         m_relax_vel},
        {"pressure", repo.get_field("p"), repo.get_int_field("iblank_node"),
         m_log_prev_p, m_relax_res_p, m_relax_p}};

    const auto& sim = m_incflo.sim();
    const amrex::Real time_fillpatch = sim.is_during_overset_advance()
                                           ? sim.time().new_time()
                                           : sim.time().current_time();

    std::ofstream out;
    if (s_log_exchange && amrex::ParallelDescriptor::IOProcessor()) {
        out.open("exchange_sgf.log", std::ios::app);
        if (m_log_step == 0 && m_log_pass == 0) {
            out << "# step pass field rms_change max_change n_fringe "
                   "mean_change omega\n";
        }
        out << std::setprecision(6) << std::scientific;
    }
    for (auto& it : items) {
        const int nc = it.fld.num_comp();
        it.prev.resize(nlevels);
        it.res.resize(nlevels);
        double ss = 0.0, mx = 0.0, cnt = 0.0, sm = 0.0;
        double rr = 0.0, rp = 0.0;
        std::vector<std::unique_ptr<amrex::MultiFab>> dv(nlevels);
        if (m_have_log_prev) {
            for (int lev = 0; lev < nlevels; ++lev) {
                const auto& cur = it.fld(lev);
                const auto& period = repo.mesh().Geom(lev).periodicity();
                dv[lev] = std::make_unique<amrex::MultiFab>(
                    cur.boxArray(), cur.DistributionMap(), nc, 0);
                auto& d = *dv[lev];
                amrex::MultiFab m(cur.boxArray(), cur.DistributionMap(), 1, 0);
                const auto& da = d.arrays();
                const auto& ma = m.arrays();
                const auto& ca = cur.const_arrays();
                const auto& pa = it.prev[lev]->const_arrays();
                const auto& iba = it.ib(lev).const_arrays();
                amrex::ParallelFor(
                    d, amrex::IntVect(0),
                    [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                        const bool f = (iba[nbx](i, j, k) == -1);
                        ma[nbx](i, j, k) = f ? 1.0 : 0.0;
                        for (int n = 0; n < nc; ++n) {
                            da[nbx](i, j, k, n) =
                                f ? (ca[nbx](i, j, k, n) - pa[nbx](i, j, k, n))
                                  : 0.0;
                        }
                    });
                amrex::Gpu::streamSynchronize();
                const double c = m.norm2(0, period);
                cnt += c * c;
                for (int n = 0; n < nc; ++n) {
                    const double v = d.norm2(n, period);
                    ss += v * v;
                    sm += d.sum_unique(n, false, period);
                    mx = std::max(mx, d.norm0(n));
                }
                rr += amrex::MultiFab::Dot(d, 0, d, 0, nc, 0);
                if (it.st.have_res) {
                    rp += amrex::MultiFab::Dot(*it.res[lev], 0, d, 0, nc, 0);
                }
            }
        }

        // Aitken relaxes from the step's third exchange on (pass >= 2), with
        // omega = 1 before seeding the recursion; fixed relaxation from the
        // second (pass >= 1).
        double omega = 1.0;
        if (er::aitken && m_have_log_prev && m_log_pass >= 2 &&
            it.st.have_res) {
            omega = er::aitken_omega(it.st.omega, rr, rp, it.st.rr);
        } else if (er::fixed && m_have_log_prev && m_log_pass >= 1) {
            omega = (std::string(it.name) == "pressure") ? er::omega_pressure
                                                         : er::omega_velocity;
        }
        if (m_have_log_prev && omega != 1.0) {
            for (int lev = 0; lev < nlevels; ++lev) {
                auto& cur = it.fld(lev);
                const auto& da = dv[lev]->const_arrays();
                const auto& pa = it.prev[lev]->const_arrays();
                const auto& iba = it.ib(lev).const_arrays();
                const auto& ca = cur.arrays();
                amrex::ParallelFor(
                    *dv[lev], amrex::IntVect(0),
                    [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                        if (iba[nbx](i, j, k) != -1) return;
                        for (int n = 0; n < nc; ++n) {
                            ca[nbx](i, j, k, n) =
                                pa[nbx](i, j, k, n) +
                                omega * da[nbx](i, j, k, n);
                        }
                    });
            }
            amrex::Gpu::streamSynchronize();
            it.fld.fillpatch(time_fillpatch);
        }

        if (m_have_log_prev && out.is_open()) {
            const double rms = cnt > 0.0 ? std::sqrt(ss / (cnt * nc)) : 0.0;
            // Signed mean over fringe points and components: rms^2 - mean^2
            // is the part of the change that is not a uniform shift.
            const double mean = cnt > 0.0 ? sm / (cnt * nc) : 0.0;
            out << m_log_step << " " << m_log_pass << " " << it.name << " "
                << rms << " " << mx << " " << static_cast<long>(cnt) << " "
                << mean << " " << omega << "\n";
        }

        // Residual history for the next pass of this step (none across steps)
        if (m_have_log_prev && m_log_pass >= 1) {
            for (int lev = 0; lev < nlevels; ++lev) {
                it.res[lev] = std::move(dv[lev]);
            }
            it.st.have_res = true;
            it.st.omega = omega;
            it.st.rr = rr;
        } else {
            it.st.have_res = false;
        }

        for (int lev = 0; lev < nlevels; ++lev) {
            const auto& cur = it.fld(lev);
            if (!it.prev[lev]) {
                it.prev[lev] = std::make_unique<amrex::MultiFab>(
                    cur.boxArray(), cur.DistributionMap(), nc, 0);
            }
            amrex::MultiFab::Copy(*it.prev[lev], cur, 0, 0, nc, 0);
        }
    }
    m_have_log_prev = true;
    ++m_log_pass;
}

void KynemaSGF::pressure_time_levels_update()
{
    // On entry, fringe nodes (iblank_node == -1) of p hold the value just
    // received from UGF: p^n on the step's first exchange (UGF's NP1 is a
    // copy of p^n then) and UGF's latest p^{n+1} on later ones.
    auto& repo = m_incflo.repo();
    auto& p = repo.get_field("p");
    const auto& iblank = repo.get_int_field("iblank_node");
    const int nlevels = repo.num_active_levels();
    const bool first_pass = (m_exchanges_in_step == 0);
    ++m_exchanges_in_step;

    if (first_pass) {
        // Rotate: last step's first-exchange values become p^{n-1}
        if (m_have_p_first) {
            std::swap(m_p_prev, m_p_first);
            m_have_p_prev = true;
        }
        m_p_first.resize(nlevels);
        for (int lev = 0; lev < nlevels; ++lev) {
            if (!m_p_first[lev]) {
                m_p_first[lev] = std::make_unique<amrex::MultiFab>(
                    p(lev).boxArray(), p(lev).DistributionMap(),
                    p(lev).nComp(), 0);
            }
            amrex::MultiFab::Copy(*m_p_first[lev], p(lev), 0, 0, 1, 0);
        }
        m_have_p_first = true;
        // First step (no p^{n-1}) or first-pass rule off: keep received p^n
        if (!m_have_p_prev || !s_ptl_first_pass) return;
    }

    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& ib = iblank(lev).const_arrays();
        const auto& pa = p(lev).arrays();
        const auto& pn = m_p_first[lev]->const_arrays();
        if (first_pass) {
            // p^{n+1/2} = 1.5 p^n - 0.5 p^{n-1}
            const auto& pnm1 = m_p_prev[lev]->const_arrays();
            amrex::ParallelFor(
                p(lev), amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                    if (ib[nbx](i, j, k) == -1) {
                        pa[nbx](i, j, k) = 1.5 * pn[nbx](i, j, k) -
                                           0.5 * pnm1[nbx](i, j, k);
                    }
                });
        } else {
            // p^{n+1/2} = 0.5 (p^n + p^{n+1})
            amrex::ParallelFor(
                p(lev), amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                    if (ib[nbx](i, j, k) == -1) {
                        pa[nbx](i, j, k) =
                            0.5 * (pn[nbx](i, j, k) + pa[nbx](i, j, k));
                    }
                });
        }
    }
    amrex::Gpu::streamSynchronize();

    const amrex::Real time_fillpatch =
        m_incflo.sim().is_during_overset_advance()
            ? m_incflo.sim().time().new_time()
            : m_incflo.sim().time().current_time();
    p.fillpatch(time_fillpatch);
}

int KynemaSGF::overset_update_interval()
{
    const int regrid_int = m_incflo.sim().time().regrid_interval();
    return regrid_int > 0 ? regrid_int : 100000000;
}

int KynemaSGF::time_index() { return m_incflo.sim().time().time_index(); }

} // namespace driver
