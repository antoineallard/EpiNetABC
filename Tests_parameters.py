from probabilistic_epidemic_forecasting import Simulation, Analysis
import matplotlib.pyplot as plt


if __name__ == "__main__":

    config_dict = {'param_A': {'distribution': 'normal', # mean R0 (NBinom) or kapppa (PowExpCut)
                                                          # high R0 increases dramatically simulation time
                          # Change the parameters corresponding to the chosen distribution
                          'uniform': {'low': 1.,
                                      'high': 3.},
                          'gamma': {'a': 1.5,             # a is corresponding to shape and b to scale, see
                                    'b': 1.},             # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html for mode details
                          'normal': {'mean': 2,
                                     'std': 0.5}},

                   'param_B': {'distribution': 'uniform', # dispersion k (NBinom) or tau (PowExpCut)
                         'uniform': {'low': 0.0001,
                                     'high': 0.5},
                         'normal': {'mean': 0.1,
                                     'std': 0.2}},

                   'alpha': {'distribution': 'uniform',  # Probability of having zero secondary infections 0 =< alpha =< 1
                             'uniform': {'low': 0.30,    # only used for PowExpcut distr, ignored otherwise
                                         'high': 0.80}},

                   'sigma': {'distribution': 'uniform',  # Mean serial time between two infected generations [days]
                             'uniform': {'low': 10,
                                         'high': 25}},
                   'gamma_shape': 2,                     # shape of the gamma serial time distribution

                   'seed': 1,                            # Number of initial infected persons
                   'max_cases': 1e4,                     # Maximum cases before the simulation is stopped
                   'max_time': 90,                      # Maximum simulation days

                   'rel_tol': 0.30,                      # Relative tolerance between real curve and simulated at the end of the simulation
                   'N_simulations': 100000,             # Must be > 10000

                   'excess_outward_degree_distributions': ['NBinom'], # [str] for undirected, list of str for Directed eg: [in_deg, out_deg]
                                                        # If you want to try a new distr, implement in NetworkToolKit
                   'notes': ''}

    simulation_example = Simulation()
    simulation_example.set_pure_random_configuration(config=config_dict)
    simulation_example.save_configuration()
    simulation_example.run_simulations()
    simulation_example.run_undirected_contagion_network_projection()
    #simulation_example.run_directed_contagion_network_projection(a_values = [0.0, 0.25, 0.5, 0.75, 1.0])
    path_to_results_folder = simulation_example.save_simulation_results(keep_rejected_simulations=False)  # Recommended

    analysis_example = Analysis(path_to_results_folder)
    analysis_example.refine_tolerance(up_tol=0.30, down_tol=-0.30, n_eval=2) # Equidistant evaluations, excluding day 0
    analysis_example.refine_tolerance(up_tol=0.30, down_tol=-0.05, n_eval=2) # Equidistant evaluations, excluding day 0
    analysis_example.generate_prior_posterior_parameter_distributions_figure()
    analysis_example.generate_ABC_figure()
    analysis_example.compute_and_draw_small_size_components_distributions(ntwrk_d_distr=['Poisson', 'NBinom'], color='orange', s_max=64, a=0.05)





