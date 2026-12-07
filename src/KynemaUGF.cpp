#include "KynemaUGF.h"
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
KynemaUGF::FirstPass KynemaUGF::s_ptl_first_pass =
    KynemaUGF::FirstPass::Extrapolate;

void KynemaUGF::pre_advance_stage0(size_t inonlin)
{
    if (inonlin < 1) m_exchanges_in_step = 0;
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
    if (s_log_exchange) log_exchange_change();
    if (s_pressure_time_levels) pressure_time_levels_update();
}

void KynemaUGF::log_exchange_change()
{
    // See KynemaSGF::log_exchange_change. Locally owned fringe nodes only, so
    // shared nodes count once.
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
    };
    Item items[] = {
        {"velocity",
         meta.get_field<double>(stk::topology::NODE_RANK, "velocity"),
         m_log_prev_vel},
        {"pressure",
         meta.get_field<double>(stk::topology::NODE_RANK, "pressure"),
         m_log_prev_p}};

    int rank = 0;
    MPI_Comm_rank(m_comm, &rank);
    std::ofstream out;
    if (rank == 0) {
        out.open("exchange_ugf.log", std::ios::app);
        if (m_log_step == 0 && m_log_pass == 0) {
            out << "# step pass field rms_change max_change n_fringe "
                   "mean_change\n";
        }
        out << std::setprecision(6) << std::scientific;
    }
    for (auto& it : items) {
        if (it.fld == nullptr || iblank == nullptr) {
            throw std::runtime_error("log_exchange_changes: missing UGF field");
        }
        const stk::mesh::Selector sel =
            meta.locally_owned_part() & stk::mesh::selectField(*it.fld);
        const auto& bkts = bulk.get_buckets(stk::topology::NODE_RANK, sel);
        std::vector<double> cur;
        double loc[3] = {0.0, 0.0, 0.0}; // sum of squares, fringe count, sum
        double lmax = 0.0;
        int nc = 1;
        size_t idx = 0;
        for (auto* b : bkts) {
            nc = static_cast<int>(stk::mesh::field_scalars_per_entity(*it.fld, *b));
            const double* d = stk::mesh::field_data(*it.fld, *b);
            const int* ib = stk::mesh::field_data(*iblank, *b);
            for (size_t in = 0; in < b->size(); ++in) {
                for (int n = 0; n < nc; ++n, ++idx) {
                    const double v = d[in * nc + n];
                    cur.push_back(v);
                    if (ib[in] != -1 || !m_have_log_prev) continue;
                    const double dv = v - it.prev.at(idx);
                    loc[0] += dv * dv;
                    loc[2] += dv;
                    lmax = std::max(lmax, std::abs(dv));
                }
                if (ib[in] == -1) loc[1] += 1.0;
            }
        }
        if (m_have_log_prev) {
            if (cur.size() != it.prev.size()) {
                throw std::runtime_error(
                    "log_exchange_changes: UGF node count changed");
            }
            double glob[3], gmax;
            MPI_Allreduce(loc, glob, 3, MPI_DOUBLE, MPI_SUM, m_comm);
            MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, m_comm);
            if (out.is_open()) {
                const double rms =
                    glob[1] > 0.0 ? std::sqrt(glob[0] / (glob[1] * nc)) : 0.0;
                const double mean =
                    glob[1] > 0.0 ? glob[2] / (glob[1] * nc) : 0.0;
                out << m_log_step << " " << m_log_pass << " " << it.name << " "
                    << rms << " " << gmax << " " << static_cast<long>(glob[1])
                    << " " << mean << "\n";
            }
        }
        it.prev.swap(cur);
    }
    m_have_log_prev = true;
    ++m_log_pass;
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
