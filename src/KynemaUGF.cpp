#include "KynemaUGF.h"
#include "ExchangeRelaxation.h"
#include "KynemaUGFEnv.h"
#include "Realm.h"
#include "TimeIntegrator.h"
#include "overset/ExtOverset.h"
#include "overset/TiogaRef.h"

#include "stk_mesh/base/BulkData.hpp"
#include "stk_mesh/base/Field.hpp"
#include "stk_mesh/base/MetaData.hpp"
#include "stk_mesh/base/Selector.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

#include "Kokkos_Core.hpp"
#include "tioga.h"
#include "HypreNGP.h"

namespace driver {

void KynemaUGF::initialize()
{
    Kokkos::initialize();
    // Hypre initialization
    kynema_ugf_hypre::hypre_initialize();
    kynema_ugf_hypre::hypre_set_params();
}

void KynemaUGF::finalize()
{
    // Hypre cleanup
    kynema_ugf_hypre::hypre_finalize();

    if (Kokkos::is_initialized()) {
        Kokkos::finalize();
    }
}

KynemaUGF::KynemaUGF(
    int id,
    stk::ParallelMachine comm,
    const YAML::Node& inp_yaml,
    const std::string& logfile,
    const std::vector<std::string>& fnames,
    TIOGA::tioga& tg)
    : m_doc(inp_yaml), m_sim(m_doc), m_fnames(fnames), m_id(id), m_comm(comm)
{
    auto& env = sierra::kynema_ugf::KynemaUGFEnv::self();
    env.parallelCommunicator_ = comm;
    MPI_Comm_size(comm, &env.pSize_);
    MPI_Comm_rank(comm, &env.pRank_);

    ::tioga_kynema_ugf::TiogaRef::self(&tg);

    env.set_log_file_stream(logfile);
}

KynemaUGF::~KynemaUGF() = default;

void KynemaUGF::init_prolog(bool multi_solver_mode)
{
    // Dump the input yaml to the start of the logfile
    // before the kynema_ugf banner
    auto& env = sierra::kynema_ugf::KynemaUGFEnv::self();
    env.kynema_ugfOutputP0() << std::string(20, '#') << " INPUT FILE START "
                             << std::string(20, '#') << std::endl;
    sierra::kynema_ugf::KynemaUGFParsingHelper::emit(
        *env.kynema_ugfLogStream_, m_doc);
    env.kynema_ugfOutputP0() << std::string(20, '#') << " INPUT FILE END   "
                             << std::string(20, '#') << std::endl;

    m_sim.load(m_doc);
    if (m_sim.timeIntegrator_->overset_ != nullptr)
        m_sim.timeIntegrator_->overset_->set_multi_solver_mode(
            multi_solver_mode);
    m_sim.breadboard();
    m_sim.init_prolog();
}

void KynemaUGF::init_epilog() { m_sim.init_epilog(); }

void KynemaUGF::prepare_solver_prolog()
{
    m_sim.timeIntegrator_->prepare_for_time_integration();
}

void KynemaUGF::prepare_solver_epilog()
{
    for (auto* realm : m_sim.timeIntegrator_->realmVec_)
        realm->output_converged_results();
}

bool KynemaUGF::s_pressure_time_levels = false;
bool KynemaUGF::s_log_exchange = false;
bool KynemaUGF::s_extrapolate_velocity = false;
KynemaUGF::FirstPass KynemaUGF::s_ptl_first_pass =
    KynemaUGF::FirstPass::Extrapolate;

void KynemaUGF::pre_advance_stage0(size_t inonlin)
{
    if (inonlin < 1) m_exchanges_in_step = 0;
    if (inonlin < 1) m_vel_exchanges_in_step = 0;
    if (inonlin < 1) {
        ++m_log_step;
        m_log_pass = 0;
    }
    m_sim.timeIntegrator_->prepare_time_step(inonlin);
}

void KynemaUGF::pre_advance_stage1(size_t inonlin)
{
    m_sim.timeIntegrator_->pre_realm_advance_stage1(inonlin);
}

void KynemaUGF::pre_advance_stage2(size_t inonlin)
{
    m_sim.timeIntegrator_->pre_realm_advance_stage2(inonlin);
}

double KynemaUGF::get_time()
{
    return m_sim.timeIntegrator_->get_current_time();
}

double KynemaUGF::get_timestep_size()
{
    return m_sim.timeIntegrator_->get_time_step();
}

void KynemaUGF::set_timestep_size(const double dt)
{
    m_sim.timeIntegrator_->set_time_step(dt);
}

bool KynemaUGF::is_fixed_timestep_size()
{
    return m_sim.timeIntegrator_->get_is_fixed_time_step();
}

void KynemaUGF::advance_timestep(size_t /*inonlin*/)
{
    for (auto* realm : m_sim.timeIntegrator_->realmVec_) {
        realm->advance_time_step();
        realm->process_multi_physics_transfer();
    }
}

void KynemaUGF::additional_picard_iterations(const int n)
{
    for (auto* realm : m_sim.timeIntegrator_->realmVec_)
        realm->nonlinear_iterations(n);
}

void KynemaUGF::post_advance() { m_sim.timeIntegrator_->post_realm_advance(); }

void KynemaUGF::pre_overset_conn_work()
{
    m_sim.timeIntegrator_->overset_->pre_overset_conn_work();
}

void KynemaUGF::post_overset_conn_work()
{
    m_sim.timeIntegrator_->overset_->post_overset_conn_work();
}

void KynemaUGF::register_solution()
{
    m_ncomps = m_sim.timeIntegrator_->overset_->register_solution(m_fnames);
}

void KynemaUGF::update_solution()
{
    m_sim.timeIntegrator_->overset_->update_solution();
    if (s_extrapolate_velocity) velocity_extrapolation_update();
    if (s_log_exchange || exchange_relaxation::active()) log_exchange_change();
    if (s_pressure_time_levels) pressure_time_levels_update();
}

void KynemaUGF::log_exchange_change()
{
    // See KynemaSGF::log_exchange_change. Statistics and Aitken dot products
    // use locally owned fringe nodes only, so shared nodes count once; the
    // relaxation is applied to every local fringe node (owned, shared and
    // aura), from values that agree across ranks, so copies stay consistent.
    namespace er = exchange_relaxation;
    const auto& realms = m_sim.timeIntegrator_->realmVec_;
    if (realms.size() != 1u) {
        throw std::runtime_error(
            "log_exchange_changes supports one UGF realm per solver");
    }
    auto* realm = realms.at(0);
    auto& meta = realm->meta_data();
    auto& bulk = realm->bulk_data();
    const auto* iblank = meta.get_field<int>(stk::topology::NODE_RANK, "iblank");
    struct Item
    {
        const char* name;
        stk::mesh::Field<double>* fld;
        std::vector<double>& prev;
        std::vector<double>& res;
        RelaxState& st;
    };
    Item items[] = {
        {"velocity",
         meta.get_field<double>(stk::topology::NODE_RANK, "velocity"),
         m_log_prev_vel, m_relax_res_vel, m_relax_vel},
        {"pressure",
         meta.get_field<double>(stk::topology::NODE_RANK, "pressure"),
         m_log_prev_p, m_relax_res_p, m_relax_p}};

    int rank = 0;
    MPI_Comm_rank(m_comm, &rank);
    std::ofstream out;
    if (s_log_exchange && rank == 0) {
        out.open("exchange_ugf.log", std::ios::app);
        if (m_log_step == 0 && m_log_pass == 0) {
            out << "# step pass field rms_change max_change n_fringe "
                   "mean_change omega\n";
        }
        out << std::setprecision(6) << std::scientific;
    }
    for (auto& it : items) {
        if (it.fld == nullptr || iblank == nullptr) {
            throw std::runtime_error("log_exchange_changes: missing UGF field");
        }
        const stk::mesh::Selector sel = stk::mesh::selectField(*it.fld);
        const auto& bkts = bulk.get_buckets(stk::topology::NODE_RANK, sel);
        std::vector<double> cur, d;
        // sum of squares, fringe count, sum, r.r, r.r_prev (owned nodes)
        double loc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double lmax = 0.0;
        int nc = 1;
        size_t idx = 0;
        for (auto* b : bkts) {
            nc = static_cast<int>(stk::mesh::field_scalars_per_entity(*it.fld, *b));
            const double* fd = stk::mesh::field_data(*it.fld, *b);
            const int* ib = stk::mesh::field_data(*iblank, *b);
            const bool owned = b->owned();
            for (size_t in = 0; in < b->size(); ++in) {
                const bool fringe = (ib[in] == -1);
                if (fringe && owned) loc[1] += 1.0;
                for (int n = 0; n < nc; ++n, ++idx) {
                    const double v = fd[in * nc + n];
                    cur.push_back(v);
                    double dv = 0.0;
                    if (fringe && m_have_log_prev) dv = v - it.prev.at(idx);
                    d.push_back(dv);
                    if (!fringe || !owned || !m_have_log_prev) continue;
                    loc[0] += dv * dv;
                    loc[2] += dv;
                    loc[3] += dv * dv;
                    if (it.st.have_res) loc[4] += dv * it.res.at(idx);
                    lmax = std::max(lmax, std::abs(dv));
                }
            }
        }
        double omega = 1.0;
        if (m_have_log_prev) {
            if (cur.size() != it.prev.size()) {
                throw std::runtime_error(
                    "log_exchange_changes: UGF node count changed");
            }
            double glob[5], gmax;
            MPI_Allreduce(loc, glob, 5, MPI_DOUBLE, MPI_SUM, m_comm);
            MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, m_comm);

            // Aitken from the step's third exchange on (pass >= 2), fixed
            // relaxation from the second (pass >= 1)
            if (er::aitken && m_log_pass >= 2 && it.st.have_res) {
                omega = er::aitken_omega(it.st.omega, glob[3], glob[4], it.st.rr);
            } else if (er::fixed && m_log_pass >= 1) {
                omega = (std::string(it.name) == "pressure")
                            ? er::omega_pressure
                            : er::omega_velocity;
            }
            if (omega != 1.0) {
                size_t k = 0;
                for (auto* b : bkts) {
                    double* fd = stk::mesh::field_data(*it.fld, *b);
                    const int* ib = stk::mesh::field_data(*iblank, *b);
                    for (size_t in = 0; in < b->size(); ++in) {
                        for (int n = 0; n < nc; ++n, ++k) {
                            if (ib[in] != -1) continue;
                            fd[in * nc + n] = it.prev[k] + omega * d[k];
                            cur[k] = fd[in * nc + n];
                        }
                    }
                }
                it.fld->modify_on_host();
                it.fld->sync_to_device();
            }

            if (out.is_open()) {
                const double rms =
                    glob[1] > 0.0 ? std::sqrt(glob[0] / (glob[1] * nc)) : 0.0;
                const double mean =
                    glob[1] > 0.0 ? glob[2] / (glob[1] * nc) : 0.0;
                out << m_log_step << " " << m_log_pass << " " << it.name << " "
                    << rms << " " << gmax << " " << static_cast<long>(glob[1])
                    << " " << mean << " " << omega << "\n";
            }
            if (m_log_pass >= 1) {
                it.res.swap(d);
                it.st.have_res = true;
                it.st.omega = omega;
                it.st.rr = glob[3];
            } else {
                it.st.have_res = false;
            }
        }
        it.prev.swap(cur);
    }
    m_have_log_prev = true;
    ++m_log_pass;
}

void KynemaUGF::velocity_extrapolation_update()
{
    // On the step's first exchange the fringe nodes hold the received u^n.
    // Replace it with 2 u^n - u^{n-1}, u^{n-1} being the value received on
    // the previous step's first exchange; later exchanges are left alone.
    const bool first = (m_vel_exchanges_in_step == 0);
    ++m_vel_exchanges_in_step;
    if (!first) return;
    const auto& realms = m_sim.timeIntegrator_->realmVec_;
    if (realms.size() != 1u) {
        throw std::runtime_error(
            "ugf_extrapolate_fringe_velocity supports one UGF realm per solver");
    }
    auto* realm = realms.at(0);
    auto& meta = realm->meta_data();
    auto& bulk = realm->bulk_data();
    auto* vel = meta.get_field<double>(stk::topology::NODE_RANK, "velocity");
    const auto* iblank = meta.get_field<int>(stk::topology::NODE_RANK, "iblank");
    if (vel == nullptr || iblank == nullptr) {
        throw std::runtime_error(
            "ugf_extrapolate_fringe_velocity: missing UGF fields");
    }
    const stk::mesh::Selector sel = stk::mesh::selectField(*vel);
    const auto& bkts = bulk.get_buckets(stk::topology::NODE_RANK, sel);
    std::vector<double> recv;
    for (auto* b : bkts) {
        const int nc =
            static_cast<int>(stk::mesh::field_scalars_per_entity(*vel, *b));
        const double* fd = stk::mesh::field_data(*vel, *b);
        recv.insert(recv.end(), fd, fd + b->size() * nc);
    }
    if (m_have_u_first) {
        if (m_u_first.size() != recv.size()) {
            throw std::runtime_error(
                "ugf_extrapolate_fringe_velocity: UGF node count changed");
        }
        size_t k = 0;
        for (auto* b : bkts) {
            const int nc =
                static_cast<int>(stk::mesh::field_scalars_per_entity(*vel, *b));
            double* fd = stk::mesh::field_data(*vel, *b);
            const int* ib = stk::mesh::field_data(*iblank, *b);
            for (size_t in = 0; in < b->size(); ++in) {
                for (int n = 0; n < nc; ++n, ++k) {
                    if (ib[in] != -1) continue;
                    fd[in * nc + n] = 2.0 * recv[k] - m_u_first[k];
                }
            }
        }
        vel->modify_on_host();
        vel->sync_to_device();
    }
    m_u_first.swap(recv);
    m_have_u_first = true;
}

void KynemaUGF::pressure_time_levels_update()
{
    // On entry, fringe nodes (iblank == -1) of pressure (NP1) hold the value
    // just received from SGF: its previous projection p^{n-1/2} on the
    // step's first exchange, and its latest p^{n+1/2} on later ones. UGF
    // holds fringe pressure fixed and uses it as p^{n+1}.
    const auto& realms = m_sim.timeIntegrator_->realmVec_;
    if (realms.size() != 1u) {
        throw std::runtime_error(
            "pressure_time_levels supports one UGF realm per solver");
    }
    auto* realm = realms.at(0);
    auto& meta = realm->meta_data();
    auto& bulk = realm->bulk_data();
    auto* pres = meta.get_field<double>(stk::topology::NODE_RANK, "pressure");
    const auto* iblank = meta.get_field<int>(stk::topology::NODE_RANK, "iblank");
    if (pres == nullptr || iblank == nullptr) {
        throw std::runtime_error("pressure_time_levels: missing UGF fields");
    }

    const stk::mesh::Selector sel = stk::mesh::selectField(*pres);
    const auto& bkts = bulk.get_buckets(stk::topology::NODE_RANK, sel);
    const bool first_pass = (m_exchanges_in_step == 0);
    ++m_exchanges_in_step;

    if (first_pass) {
        if (m_have_p_first) {
            std::swap(m_p_prev, m_p_first);
            m_have_p_prev = true;
        }
        m_p_first.clear();
        for (auto* b : bkts) {
            const double* pd = stk::mesh::field_data(*pres, *b);
            m_p_first.insert(m_p_first.end(), pd, pd + b->size());
        }
        m_have_p_first = true;
        // First step (no p^{n-3/2}) or first-pass rule off: keep the
        // received p^{n-1/2}
        if (!m_have_p_prev || s_ptl_first_pass == FirstPass::None) return;
        if (m_p_prev.size() != m_p_first.size()) {
            throw std::runtime_error(
                "pressure_time_levels: UGF node count changed between steps");
        }
    }

    size_t idx = 0;
    for (auto* b : bkts) {
        double* pd = stk::mesh::field_data(*pres, *b);
        const int* ib = stk::mesh::field_data(*iblank, *b);
        for (size_t in = 0; in < b->size(); ++in, ++idx) {
            if (ib[in] != -1) continue;
            if (first_pass) {
                if (s_ptl_first_pass == FirstPass::Gentle) {
                    // p^n = 1.5 p^{n-1/2} - 0.5 p^{n-3/2}
                    pd[in] = 1.5 * m_p_first[idx] - 0.5 * m_p_prev[idx];
                } else {
                    // p^{n+1} = 2.5 p^{n-1/2} - 1.5 p^{n-3/2}
                    pd[in] = 2.5 * m_p_first[idx] - 1.5 * m_p_prev[idx];
                }
            } else {
                // p^{n+1} = 1.5 p^{n+1/2} - 0.5 p^{n-1/2}
                pd[in] = 1.5 * pd[in] - 0.5 * m_p_first[idx];
            }
        }
    }
    pres->modify_on_host();
    pres->sync_to_device();
}

int KynemaUGF::overset_update_interval()
{
    for (auto& realm : m_sim.timeIntegrator_->realmVec_) {
        if (realm->does_mesh_move()) {
            return 1;
        }
    }
    return 100000000;
}

int KynemaUGF::time_index() { return m_sim.timeIntegrator_->timeStepCount_; }

void KynemaUGF::dump_simulation_time()
{
    for (auto& realm : m_sim.timeIntegrator_->realmVec_) {
        realm->dump_simulation_time();
    }
}

} // namespace driver
