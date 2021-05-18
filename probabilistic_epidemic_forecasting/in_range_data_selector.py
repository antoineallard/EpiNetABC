import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pickle


def load_simulation_configuration(path):
    with open('{}/configuration.pickle'.format(path), 'rb') as file:
        meta_data = pickle.load(file)
    return meta_data


def get_epicurve_dictionnary(dataframe):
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


def load_dataframe(path, rel_tol, complete_path=None):
    if complete_path:
        dataframe = pd.read_csv(complete_path)
    else:
        dataframe = pd.read_csv('{}/tol_{}_simulation_results.txt'.format(path, str(rel_tol).replace('.', '_')))
    return dataframe


def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt", "combined_database.txt"]
    path = "../Epidemic_forecasting_data/"
    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    combined_df = pd.read_csv(path+sheets[2])
    return confirmed_df, suspected_df, combined_df


epicuvre_dictionnary = get_epicurve_dictionnary(load_ebola_dataframes()[2])


def get_simulation_arrays(dataframe, meta_data):
    data_array = dataframe.to_numpy()
    n_params = len(meta_data['params'])
    sim_lenght = meta_data['max_time']
    simulation_results_array = data_array[:, n_params+1: n_params+sim_lenght+1]
    configuration_array = data_array[:, 1:n_params+1]
    try:
        prediction_array = data_array[:, n_params+sim_lenght+1:]
    except:
        prediction_array = np.zeros((data_array.shape[0], 3))
    return simulation_results_array, configuration_array, prediction_array


# def selected_within_stat_distance_simulation(simulation_array, rel_tolerance, simulation_lenght, epi_dict=epicuvre_dictionnary):
#     ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:simulation_lenght], ]*simulation_array.shape[0])
#     mean_rel_diff_vector = np.mean(np.multiply(np.abs(simulation_array - ebola_epicurve), 1/ebola_epicurve), axis=1)
#     selection_vector = mean_rel_diff_vector < rel_tolerance
#     return selection_vector


# def asymmetric_selected_within_meaned_stat_distance(simulation_array, up_tol, down_tol, epi_dict=epicuvre_dictionnary):
#     ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:simulation_array.shape[1]], ]*simulation_array.shape[0])
#     mean_rel_diff_vector = np.mean(np.multiply(simulation_array - ebola_epicurve, 1/ebola_epicurve), axis=1)
#     selection_vector = mean_rel_diff_vector > down_tol
#     up_selector = mean_rel_diff_vector > up_tol
#     selection_vector = selection_vector.astype(int) - up_selector.astype(int)
#     return selection_vector

def asymmetric_selected_within_max_stat_distance(simulation_array, up_tol, down_tol, n_eval, epi_dict=epicuvre_dictionnary):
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
    return selection_vector


def multiple_asymmetric_selector(path, up_tol, down_tol, n_eval):
    if down_tol > 0:
        down_tol = down_tol * -1
    meta_data = load_simulation_configuration(path)
    dataframe = load_dataframe(path, meta_data['rel_tol'])
    simulation, config, prediction = get_simulation_arrays(dataframe, meta_data=meta_data)
    #selection_vector = asymmetric_selected_within_meaned_stat_distance(simulation_array=simulation,
                #                                                up_tol=up_tol, down_tol=down_tol) # OLD function
    selection_vector = asymmetric_selected_within_max_stat_distance(simulation_array=simulation, up_tol=up_tol, down_tol=down_tol, n_eval=n_eval)  # new function
    new_data_array = dataframe.to_numpy()
    new_dataframe = pd.DataFrame(new_data_array[selection_vector.astype(bool), 1:], columns=dataframe.columns[1:])
    saving_path = path+'/asy_tol_{}_simulation_results.txt'.format(str(int(up_tol*100))+str(int(down_tol*100)))
    new_dataframe.to_csv(saving_path)
    return saving_path


if __name__ == '__main__':
    print('\n')
