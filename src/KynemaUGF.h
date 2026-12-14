#ifndef KYNEMAUGF_H
#define KYNEMAUGF_H

#include <vector>
#include <string>

#include "Simulation.h"
#include "stk_util/parallel/Parallel.hpp"
#include "yaml-cpp/yaml.h"
#include "KynemaSolver.h"

namespace TIOGA {
class tioga;
}

namespace driver {

class KynemaUGF : public KynemaSolver
{
private:
    YAML::Node m_doc;
    sierra::kynema_ugf::Simulation m_sim;
    std::vector<std::string> m_fnames;
    int m_ncomps;
    int m_id;
    //! Exchanges received so far in this time step
    int m_exchanges_in_step{0};
    int m_log_step{0};
    int m_log_pass{0};
    bool m_have_log_prev{false};
    std::vector<double> m_log_prev_vel, m_log_prev_p;
    void log_exchange_change();
    //! Fringe divergence log (s_log_divergence): step and pass counters
    int m_div_step{0};
    int m_div_pass{0};
    void log_fringe_divergence();
    //! First-exchange UGF node iblank (s_log_iblank): counts and the
    //! location of every hole and fringe node (iblank_nodes_ugf.txt)
    bool m_ib_done{false};
    void log_iblank_nodes();
    //! Pressure received at this step's and the previous step's first
    //! exchange (SGF p^{n-1/2} and p^{n-3/2}), one entry per node in bucket
    //! order; used with pressure_time_levels
    std::vector<double> m_p_first;
    std::vector<double> m_p_prev;
    bool m_have_p_first{false};
    bool m_have_p_prev{false};

    void pressure_time_levels_update();

    //! Fringe velocity received at the previous step's first exchange
    //! (u^{n-1}), one entry per node component in bucket order; used with
    //! s_extrapolate_velocity
    //! Fringe velocity received on the previous step's first exchange. Kept
    //! in memory only: it is not in the UGF restart file, so the first step
    //! after a restart is not extrapolated (SGF checkpoints its own history).
    std::vector<double> m_u_first;
    bool m_have_u_first{false};
    int m_vel_exchanges_in_step{0};
    void velocity_extrapolation_update();

public:
    //! Give UGF its fringe pressure at n+1 on every exchange, extrapolated
    //! from SGF's p^{n-1/2} and p^{n-3/2} on the first pass and from
    //! p^{n-1/2} and p^{n+1/2} on later ones
    static bool s_pressure_time_levels;
    //! Log, per exchange, the RMS and max change of the values received at
    //! fringe nodes (exchange_ugf.log)
    static bool s_log_exchange;
    //! Log, per exchange, the velocity divergence the projection would see
    //! at field nodes next to the fringe and at the other field nodes
    //! (divergence_sgf.log / divergence_ugf.log)
    static bool s_log_divergence;
    //! Write UGF node iblank counts and hole/fringe node locations after
    //! the first exchange (iblank_nodes_ugf.txt)
    static bool s_log_iblank;
    //! With pressure_time_levels, the first-pass rule: extrapolate to n+1
    //! (2.5 p^{n-1/2} - 1.5 p^{n-3/2}), gentle (1.5 p^{n-1/2} - 0.5
    //! p^{n-3/2}, centred at n), or none (keep the received p^{n-1/2})
    enum class FirstPass { Extrapolate, Gentle, None };
    static FirstPass s_ptl_first_pass;
    //! On the step's first exchange, use 2 u^n - u^{n-1} at fringe nodes
    //! instead of the received u^n (NP1 state only: Nalu has already
    //! rotated its states, so N keeps u^n)
    static bool s_extrapolate_velocity;

    static void initialize();
    static void finalize();
    static std::string change_file_name_suffix(
        std::string inpfile, std::string suffix, int index = -1)
    {
        int extloc = inpfile.rfind(".");
        std::string logfile = inpfile;
        if (index >= 0) {
            suffix = "_" + std::to_string(index) + suffix;
        }
        if (extloc != static_cast<int>(std::string::npos)) {
            logfile = inpfile.substr(0, extloc) + suffix;
        }
        return logfile;
    }
    explicit KynemaUGF(
        int id,
        stk::ParallelMachine comm,
        const YAML::Node& inp_yaml,
        const std::string& logfile,
        const std::vector<std::string>& fnames,
        TIOGA::tioga& tg);
    ~KynemaUGF();
    bool is_unstructured() override { return true; }
    bool is_amr() override { return false; }
    bool is_restart() override;
    bool is_fixed_timestep_size() override;
    int overset_update_interval() override;
    int time_index() override;
    std::string identifier() override
    {
        return ("Kynema-UGF-" + std::to_string(m_id));
    }
    MPI_Comm comm() override { return m_comm; }
    int get_ncomps() override { return m_ncomps; }

protected:
    void init_prolog(bool multi_solver_mode = true) override;
    void init_epilog() override;
    void prepare_solver_prolog() override;
    void prepare_solver_epilog() override;
    void pre_advance_stage0(size_t inonlin) override;
    void pre_advance_stage1(size_t inonlin) override;
    void pre_advance_stage2(size_t inonlin) override;
    double get_time() override;
    double get_timestep_size() override;
    void set_timestep_size(const double) override;
    void advance_timestep(size_t inonlin) override;
    void additional_picard_iterations(const int) override;
    void post_advance() override;
    void pre_overset_conn_work() override;
    void post_overset_conn_work() override;
    void register_solution() override;
    void update_solution() override;
    void dump_simulation_time() override;
    MPI_Comm m_comm;
};

} // namespace driver

#endif /* KYNEMAUGF_H */
