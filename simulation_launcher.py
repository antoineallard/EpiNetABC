from simulation import Simulation

if __name__ == "__main__":

    config_dict = {'R0': {'start': 0.1,
                          'stop': 5.0,
                          'step': 0.1},

                   'k': {'start': 0.01,
                         'stop': 25,
                         'num': 50},

                   'sigma': {'start': 10,
                             'stop': 25,
                             'step': 0.25},

                   'seed': 1,
                   'max_time': 90,
                   'max_cases': 5e4,
                   'gamma_shape': 2}

    experience = Simulation()
    experience.set_configuration(config_dict)
    experience.run_simulation()
    experience.run_final_size_beyond_R0_projection()
    experience.run_final_size_heterogenity_directed_projection()
    experience.save_configuration()
    experience.save_simulation_results()
