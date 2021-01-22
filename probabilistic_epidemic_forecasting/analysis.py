import numpy as np
import pickle
from .in_range_data_selector import multiple_asymmetric_selector


def load_simulation_configuration(path):
    with open('{}/configuration.pickle'.format(path), 'rb') as file:
        meta_data = pickle.load(file)
    return meta_data



class Analysis:

    def __init__(self, path_to_results_folder):
        self.path = path_to_results_folder
        self.meta_data = load_simulation_configuration(self.path)
        self.raw_results_path = '{}/tol_{}_simulation_results.txt'.format(self.path, str(self.meta_data['rel_tol']).replace('.', '_'))
        self.refined_results_path = None

    def refine_tolerance(self, up_tol, down_tol, n_eval):
        self.refined_results_path = multiple_asymmetric_selector(path=self.path, up_tol=up_tol, down_tol=down_tol, n_eval=n_eval)

    def draw_anterior_posterior_parameter_distributions(self):
        if self.refined_results_path: # If results have been refined,

        else:                         # use raw results

    def draw_ABC_figure(self):
        if self.refined_results_path:

        else:
    def compute_and_draw_small_size_components_distributions(self):
        if self.refined_results_path:

        else:

