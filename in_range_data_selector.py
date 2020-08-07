import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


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
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt"]
    path = "../Epidemic_forecasting_data/"
    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    return confirmed_df, suspected_df


epicuvre_dictionnary = get_epicurve_dictionnary(load_ebola_dataframes()[0])


def get_simulation_arrays(dataframe):
    data_array = dataframe.to_numpy()
    simulation_results_array = data_array[:, 4:-3]
    configuration_array = data_array[:, 1:4]
    prediction_array = data_array[:, -3:]
    return simulation_results_array, configuration_array, prediction_array


def selected_within_stat_distance_simulation(simulation_array, rel_tolerance, epi_dict=epicuvre_dictionnary):
    ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:90], ]*simulation_array.shape[0])
    mean_rel_diff_vector = np.mean(np.multiply(np.abs(simulation_array - ebola_epicurve), 1/ebola_epicurve), axis=1)
    selection_vector = mean_rel_diff_vector < rel_tolerance
    return selection_vector


def asymmetric_selected_within_stat_distance(simulation_array, up_tol, down_tol, epi_dict=epicuvre_dictionnary):
    ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:90], ]*simulation_array.shape[0])
    mean_rel_diff_vector = np.mean(np.multiply(simulation_array - ebola_epicurve, 1/ebola_epicurve), axis=1)
    selection_vector = mean_rel_diff_vector > down_tol
    selection_vector = selection_vector -  mean_rel_diff_vector > up_tol
    return selection_vector

def asymmetric_selector(path, up_tol, down_tol):
    dataframe = load_dataframe(path, 0.3)
    simulation, config, prediction = get_simulation_arrays(dataframe)
    selection_vector = asymmetric_selected_within_stat_distance(simulation_array=simulation,
                                                                up_tol=up_tol, down_tol=down_tol)
    new_data_array = dataframe.to_numpy()[selection_vector, 1:]
    new_dataframe = pd.DataFrame(new_data_array, columns=dataframe.columns[1:])
    print(dataframe.shape, new_dataframe.shape)
    saving_path = path+'/asy_tol_{}_simulation_results.txt'.format(str(int(up_tol*100))+str(int(down_tol*100)))
    new_dataframe.to_csv(saving_path)
    return saving_path



if __name__ == '__main__':
    print('\n')

