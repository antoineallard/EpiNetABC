'''
This files is useless and should be deleted ASAP
'''

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def get_epicurve_dictionnary(dataframe):
    '''
    Doublon useless
    '''
    key = "Date of symptom onset "
    time_serie_string = list(dataframe[key])
    time_serie = mdates.datestr2num(time_serie_string)

    n_bins = int(time_serie[-1] - time_serie[0])
    histogram = plt.hist(time_serie, n_bins)
    plt.close()
    epicurve = np.cumsum(histogram[0])
    epicurve_dictionnary = {}
    for days_since_outbreak, nb_infected in zip(np.arange(n_bins), epicurve):
        epicurve_dictionnary[days_since_outbreak] = nb_infected
    return epicurve_dictionnary


def load_ebola_dataframes():
    '''
    Doublon useless
    '''
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt", "combined_database.txt"]
    path = "../Epidemic_forecasting_data/"
    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    combined_df = pd.read_csv(path+sheets[2])
    return confirmed_df, suspected_df, combined_df


epicurve_dictionnary = get_epicurve_dictionnary(load_ebola_dataframes()[2])


def asymmetric_selected_within_max_stat_distance(simulation_array, up_tol, down_tol, n_eval, epi_dict=epicurve_dictionnary):
    '''
    Creates a boolean vector in which True corresponds to accepted simulations and false corresponds to rejected simulations

    Params: simulation_array: simulation array without parameters, up/down_tol(float): tolerance, n_eval(int), number of windows, 
            epi_dict=raw data dictionnary stating number of cases for each days
    '''
    sim_lenght = simulation_array.shape[1]
    dist_between_eval= int(sim_lenght/n_eval)
    evaluation_days = [eval_day+dist_between_eval-1 for eval_day in np.arange(sim_lenght)[::dist_between_eval][0:]]
    ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:sim_lenght], ]*simulation_array.shape[0])

    simulation_array_at_eval_days = simulation_array[:, evaluation_days]
    ebola_curve_at_eval_days = ebola_epicurve[:, evaluation_days]

    up_tolerance_bool_array = np.isclose(simulation_array_at_eval_days, ebola_curve_at_eval_days , rtol=up_tol)
    down_tolerance_bool_array = ~(np.multiply(simulation_array_at_eval_days - ebola_curve_at_eval_days, 1/ebola_curve_at_eval_days) < down_tol)

    tolerance_score = np.sum(np.multiply(up_tolerance_bool_array, down_tolerance_bool_array), axis=1)
    selection_vector = tolerance_score.astype(int) == n_eval
    return selection_vector, ebola_epicurve


if __name__ == '__main__':
    print('\n')
