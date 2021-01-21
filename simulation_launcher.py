from probabilistic_epidemic_forecasting import Simulation
print(dir(Simulation))
if __name__ == "__main__":

    config_dict = {'param_A': {'distribution': 'uniform', # R0 or kapppa
                          'uniform': {'low': 1,
                                      'high': 3.},
                          'gamma': {'a': 1.5,
                                    'b': 1},
                          'normal': {'mean': 1.5,
                                     'std': 0.5}},

                   'param_B': {'distribution': 'uniform', #dispersion_k or tau
                         'uniform': {'low': 0.0001,
                                     'high': 0.5},
                         'normal': {'mean': 0.1,
                                     'std': 0.2}},

                   'sigma': {'distribution': 'uniform',
                             'uniform': {'low': 10,
                                         'high': 25}},
                   'alpha': {'distribution': 'uniform', # Only used for PowExpcut distr, ignored otherwise
                             'uniform': {'low': 0.30,
                                         'high': 0.80}},

                   'N_simulations': 5000000, # Must be > 10K
                   'rel_tol': 0.30,
                   'seed': 1,
                   'max_time': 120,
                   'max_cases': 1e4,
                   'gamma_shape': 2,

                   'degree_distributions': ['NBinom'], # [str] for Directed, list of str for undirected eg: [in_deg, out_deg]
                                                    # If you want to try a new distr, implement in NetworkToolKit
                   'notes': ''}

    experience = Simulation()
    #experience.set_recombinatory_configuration(config_dict)
    experience.set_pure_random_configuration(config_dict)
    experience.run_simulation()
    #experience.run_final_size_beyond_R0_projection()
    #experience.run_final_size_heterogenity_directed_projection()
    experience.save_configuration()
    experience.save_simulation_results()
