from fast_simulation import Simulation

if __name__ == "__main__":

    config_dict = {'R0': {'distribution': 'normal',
                          'gamma': {'a': 1.5,
                                    'b': 1},
                          'normal': {'mean': 1.5,
                                     'std': 0.35}},

                   'k': {'distribution': 'normal',
                         'uniform': {'low': 0,
                                     'high': 2},
                         'normal': {'mean': 0.1,
                                     'std': 0.2}},

                   'sigma': {'distribution': 'uniform',
                             'uniform': {'low': 12,
                                         'high': 25}},

                   'N_simulations': 5000000,
                   'rel_tol': 0.30,
                   'seed': 1,
                   'max_time': 90,
                   'max_cases': 5e4,
                   'gamma_shape': 2,

                   'notes': ''}

    experience = Simulation()
    #experience.set_recombinatory_configuration(config_dict)
    experience.set_pure_random_configuration(config_dict)
    experience.run_simulation()
    experience.run_final_size_beyond_R0_projection()
    experience.run_final_size_heterogenity_directed_projection()
    experience.save_configuration()
    experience.save_simulation_results()
