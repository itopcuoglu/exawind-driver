#include "src/incflo.H"
#include "SGFTiogaIface.h"
#include "KynemaSolver.h"

#include <memory>
#include <vector>

namespace TIOGA {
class tioga;
}

namespace driver {

class KynemaSGF : public KynemaSolver
{
private:
    incflo m_incflo;
    SGFTiogaIface m_tgiface;
    std::vector<std::string> m_cell_vars;
    std::vector<std::string> m_node_vars;
    //! Current outer nonlinear iteration within the time step
    size_t m_inonlin{0};
    //! Exchanges received so far in this time step
    int m_exchanges_in_step{0};
    int m_log_step{0};
    int m_log_pass{0};
    bool m_have_log_prev{false};
    std::vector<std::unique_ptr<amrex::MultiFab>> m_log_prev_vel, m_log_prev_p;
    void log_exchange_change();
    //! Fringe divergence log (s_log_divergence): step and pass counters
    int m_div_step{0};
    int m_div_pass{0};
    void log_fringe_divergence();
    //! Fringe mass-flux log (s_log_flux): step and pass counters
    int m_flux_step{0};
    int m_flux_pass{0};
    void log_fringe_flux();
    //! iblank count log (s_log_iblank): step and pass counters
    int m_ib_step{0};
    int m_ib_pass{0};
    //! First-exchange hole/fringe/field-next-to-hole cells (level, type,
    //! x, y, z), gathered to iblank_cells_sgf.txt
    std::vector<double> m_ib_cells;
    void log_iblank_counts();
    //! Fringe pressure received at this step's and the previous step's
    //! first exchange (UGF p^n and p^{n-1}); used with pressure_time_levels
    std::vector<std::unique_ptr<amrex::MultiFab>> m_p_first;
    std::vector<std::unique_ptr<amrex::MultiFab>> m_p_prev;
    bool m_have_p_first{false};
    bool m_have_p_prev{false};

    void pressure_time_levels_update();

public:
    //! Fringe pressure SGF uses on outer iterations after the first:
    //! received from the other solvers (default), kept from the first
    //! exchange of the step, or the average of the two
    enum class LaterPassPressure { Received, First, Average };
    static LaterPassPressure s_later_pass_pressure;

    //! Give SGF its fringe pressure at n+1/2 on every exchange: from UGF's
    //! p^n and p^{n-1} on the first pass, and p^n and p^{n+1} on later ones
    static bool s_pressure_time_levels;
    //! Log, per exchange, the RMS and max change of the values received at
    //! fringe points (exchange_sgf.log)
    static bool s_log_exchange;
    //! Log, per exchange, the velocity divergence the projection would see
    //! at field nodes next to the fringe and at the other field nodes
    //! (divergence_sgf.log / divergence_ugf.log)
    static bool s_log_divergence;
    //! Log, per exchange, the net mass flux out of SGF's fringe region
    //! through the faces between field and fringe cells (flux_sgf.log)
    static bool s_log_flux;
    //! Log, per exchange and per level, the number of hole, fringe and
    //! field cells and of field cells sharing a face with a hole cell
    //! (iblank_sgf.log)
    static bool s_log_iblank;
    //! With pressure_time_levels: apply the first-pass rule (1.5 p^n -
    //! 0.5 p^{n-1}); if false, the first pass keeps the received p^n
    static bool s_ptl_first_pass;

    static void
    initialize(MPI_Comm comm, const std::string& inpfile, std::ofstream& out);
    static void finalize();
    explicit KynemaSGF(
        const std::vector<std::string>&,
        const std::vector<std::string>&,
        TIOGA::tioga&);
    ~KynemaSGF();
    bool is_unstructured() override { return false; }
    bool is_amr() override { return true; }
    bool is_restart() override;
    bool is_fixed_timestep_size() override;
    int overset_update_interval() override;
    int time_index() override;
    std::string identifier() override { return "Kynema-SGF"; }
    MPI_Comm comm() override { return m_comm; }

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
    void additional_picard_iterations(const int) override {};
    void post_advance() override;
    void pre_overset_conn_work() override;
    void post_overset_conn_work() override;
    void register_solution() override;
    void update_solution() override;
    void update_solution_received();
    void dump_simulation_time() override {};
    MPI_Comm m_comm;
};

} // namespace driver
