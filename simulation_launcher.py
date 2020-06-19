from simulation import Simulation

if __name__ == "__main__":

    config_dict = {'R0': {'start': 0.5,
                          'stop': 8.5,
                          'step': 0.5},

                   'k': {'start': 0.01,
                         'stop': 10,
                         'num': 10},

                   'sigma': {'start': 7,
                             'stop': 15,
                             'step': 1},

                   'seed': 1,
                   'max_time': 90,
                   'max_cases': 5e4,
                   'gamma_shape': 2}

    experience = Simulation()
    experience.set_configuration(config_dict)
    experience.run_simulation()
    experience.run_final_size_projection()
    experience.save_configuration()
    experience.save_simulation_results()
