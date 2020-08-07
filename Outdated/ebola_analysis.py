import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as transforms
import pandas as pd
import pickle
import seaborn as sns
from tqdm import tqdm
import json


def load_Pypline_dataframe(path):
    dataframe = pd.read_csv('{}/simulation_results.txt'.format(path))
    return dataframe


def load_simulation_configuration(path):
    with open('{}/configuration.pickle'.format(path), 'rb') as file:
        meta_data = pickle.load(file)
    return meta_data


def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt"]
    path = "../../Epidemic_forecasting_data/"

    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])

    return confirmed_df, suspected_df


def draw_epicurve(dataframe):
    key = "Date of symptom onset "
    time_serie_string = list(dataframe[key])
    time_serie = mdates.datestr2num(time_serie_string)

    n_bins = int(time_serie[-1] - time_serie[0])
    histogram = plt.hist(time_serie, n_bins)
    epicurve = np.cumsum(histogram[0])
    plt.close()
    fig, ax = plt.subplots(1, 1)
    ax.plot(np.arange(n_bins), epicurve)
    plt.show()
    return np.arange(n_bins), epicurve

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


def get_simulation_arrays(dataframe):
    data_array = dataframe.to_numpy()
    simulation_results_array = data_array[:, 4:-1]
    configuration_array = data_array[:, 1:4]
    prediction_array = data_array[:, -1:]
    return simulation_results_array, configuration_array, prediction_array


def selected_in_range_simulation(simulation_array, dates, rel_tolerance, epi_dict):
    selection_vector_list = []
    for date in dates:
        nb_infected = epi_dict[date]
        lower_bound, uppper_bound = nb_infected/(1+rel_tolerance), nb_infected*(1+rel_tolerance)
        selection_vector = simulation_array[:, date] < uppper_bound
        final_selection_vector = np.multiply(simulation_array[:, date], selection_vector) > lower_bound
        selection_vector_list.append(final_selection_vector)
    final_selection_vector = np.prod(np.vstack(selection_vector_list), axis=0)
    return final_selection_vector.astype('bool')


def selected_within_stat_distance_simulation(simulation_array, rel_tolerance, epi_dict):
    ebola_epicurve = np.array([epi_dict[key] for key in epi_dict.keys()][:90])
    rel_diff_array = np.zeros(simulation_array.shape)
    for i, line in enumerate(simulation_array): # The for loop is to avoid 'Killed' error because vectorized operation
        rel_diff_array[i] = np.multiply(np.abs(line - ebola_epicurve), 1/ebola_epicurve)     # exceeds RAM available

    mean_rel_diff_vector = np.mean(rel_diff_array, axis=1)
    final_selection_vector = mean_rel_diff_vector < rel_tolerance
    return final_selection_vector


def draw_complete_figure(simulation_array, config_array, projection_array, selection_vector, relative_tolerance, epi_dict):
    ebola_epicurve = np.array([epi_dict[key] for key in epi_dict.keys()])
    fig = plt.figure(constrained_layout=True, figsize=(12, 6.75))
    gs = fig.add_gridspec(3, 3)
    fig_ax1 = fig.add_subplot(gs[0, :])

    for simulation_curve in simulation_array[selection_vector, :]:
        fig_ax1.plot(np.arange(90), simulation_curve[:90], color='grey', linewidth=.5)

    fig_ax1.text(0.55, 0.85, color='grey', s='{:d} % tolerance'.format(int(relative_tolerance*100)), transform=fig_ax1.transAxes)
    fig_ax1.fill_between(np.arange(90), ebola_epicurve[:90]*(relative_tolerance+1),
                         ebola_epicurve[:90]*(-relative_tolerance+1), color='paleturquoise')
    fig_ax1.set_title('{:d} retained trajectories \n out of {:d} '.format(np.sum(selection_vector), np.shape(simulation_array)[0]))
    fig_ax1.set_ylabel('Cases')
    fig_ax1.set_xlabel('Days since outbreak', labelpad=-5)

    fig_ax2 = fig.add_subplot(gs[1, 0])
    R0_list = config_array[selection_vector, 0]
    sns.kdeplot(R0_list, shade=True, cut=0, ax=fig_ax2, color='blue')
    sns.rugplot(R0_list, ax=fig_ax2, color='grey')
    fig_ax2.set_xlabel(r'$R_0$')


    fig_ax3 = fig.add_subplot(gs[1, 1])
    k_list = config_array[selection_vector, 1]
    sns.kdeplot(k_list, shade=True, ax=fig_ax3, cut=0, color='orange')
    sns.rugplot(k_list, ax=fig_ax3, color='grey')
    fig_ax3.set_xlabel(r'$k$')


    fig_ax4 = fig.add_subplot(gs[1, 2])
    sigma_list = config_array[selection_vector, 2]
    sns.kdeplot(sigma_list, shade=True, ax=fig_ax4, cut=0, color='green')
    sns.rugplot(sigma_list, ax=fig_ax4, color='grey')
    fig_ax4.set_xlabel(r'$\sigma$')


    fig_ax5 = fig.add_subplot(gs[2, 0])
    sns.kdeplot(projection_array[selection_vector, 0], shade=True, color='red', ax=fig_ax5, cut=0)
    fig_ax5.set_xlabel(r'Beyond $R_0$ projection')

    fig_ax6 = fig.add_subplot(gs[2, 1])
    Poisson_Poisson_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 1]])
    for index, a_value in enumerate(Poisson_Poisson_projection[0, :, 0]):
        sns.kdeplot(Poisson_Poisson_projection[selection_vector, index, 2], ax=fig_ax6, cut=0)
    fig_ax6.set_xlabel(r'Heterogeniety Poiss-Poiss projection')

    fig_ax7 = fig.add_subplot(gs[2, 2])
    Poisson_NBinom_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 2]])
    for index, a_value in enumerate(Poisson_NBinom_projection[0, :, 0]):
        sns.kdeplot(Poisson_NBinom_projection[selection_vector, index, 2], label='a={}'.format(a_value), ax=fig_ax7, cut=0)
    fig_ax7.set_xlabel(r'Heterogeniety Poiss-NBinom projection')


def draw_total_cone_figure(simulation, rel_tol:float, path:str, epi_dict:dict, meta_data:dict):
    selection_vec = selected_within_stat_distance_simulation(simulation, rel_tolerance=rel_tol, epi_dict=epidemic_dict)
    draw_prior_posterior_distributions(config, selection_vec, path=path)
    draw_complete_figure(simulation, config, projection, selection_vector=selection_vec, meta_data=meta_data,
                         epi_dict=epi_dict, relative_tolerance=rel_tol)
    plt.savefig('{}/suspected_total_cone_figure.png'.format(path), dpi=100, bbox='tight')
    plt.show()


def draw_prior_posterior_distributions(configuration_array, selection_vector, path):
    fig, ax = plt.subplots(2, 3, figsize=(9, 7))
    prior_R0 = configuration_array[:, 0]
    posterior_R0 = prior_R0[selection_vector]
    prior_R0_median, posterior_R0_median = np.median(prior_R0), np.median(posterior_R0)
    prior_k = configuration_array[:, 1]
    posterior_k = prior_k[selection_vector]
    prior_k_median, posterior_k_median = np.median(prior_k), np.median(posterior_k)
    prior_sigma = configuration_array[:, 2]
    posterior_sigma = prior_sigma[selection_vector]
    prior_sigma_median, posterior_sigma_median = np.median(prior_sigma), np.median(posterior_sigma)

    sns.kdeplot(prior_R0, shade=True, ax=ax[0, 0], cut=0, color='lightblue')
    sns.kdeplot(posterior_R0, shade=True, ax=ax[1, 0], cut=0, color='blue')
    sns.kdeplot(prior_k, shade=True, ax=ax[0, 1], cut=0, color='orange')
    sns.kdeplot(posterior_k, shade=True, ax=ax[1, 1], cut=0, color='darkorange')
    sns.kdeplot(prior_sigma, shade=True, ax=ax[0, 2], cut=0, color='lightgreen')
    sns.kdeplot(posterior_sigma, shade=True, ax=ax[1, 2], cut=0, color='green')
    ax[0, 0].set_title('R0', fontsize=20)
    ax[0, 0].set_ylabel('PRIOR', fontsize=20)
    ax[1, 0].set_ylabel('POSTERIOR', fontsize=20)
    ax[0, 1].set_title('k', fontsize=20)
    ax[0, 2].set_title(r'$\sigma$', fontsize=20)
    lst_medians = [prior_R0_median, prior_k_median, prior_sigma_median, posterior_R0_median, posterior_k_median, posterior_sigma_median]
    for i, ax in enumerate(ax.ravel()):
        ax.get_yaxis().set_ticks([])
        ax.axvline(x=lst_medians[i], linestyle='--', color='grey')
        ax.text(x=lst_medians[i]+lst_medians[i]*0.1, y=0.9, s=r'$\tilde{x}$'+'={:.2f}'.format(lst_medians[i]), transform=transforms.blended_transform_factory(
            ax.transData, ax.transAxes))



def colossicus_breaker(path, rel_tol, epi_dict):  # Use for gigantic arrays saved in txt
    #ebola_epicurve = np.array([epi_dict[key] for key in epi_dict.keys()][:90])
    #simulation = []
    #selection_vector = []
    #print('Loading gigantic file...')
    #with open(path+'/temporary_results.txt') as gigantic_file:
    #    for i, line in tqdm(enumerate(gigantic_file)):
    #        line = np.fromstring(line, sep='    ')
    #        mean_rel_diff = np.mean(np.multiply(np.abs(line[3:] - ebola_epicurve), 1 / ebola_epicurve))
    #        if mean_rel_diff < rel_tol:
    #            simulation.append(line)
    #            selection_vector.append(1)
    #        else:
    #            selection_vector.append(0)
    #np.savetxt(path+'/tol_{}_selected_simulation_results.txt'.format(str(rel_tol).replace('.', '_')), simulation)
    #np.savetxt(path+'/tol_{}_selection_vector.txt'.format(str(rel_tol).replace('.', '_')), selection_vector)
    #config_array, simulation_array = np.array(simulation)[:, :3], np.array(simulation)[:, 3:]
    #sel_vector = np.ones((simulation_array.shape[0]), dtype=bool)
    #draw_complete_figure(simulation_array=simulation_array, config_array=config_array,projection_array=None,
    #                     selection_vector=sel_vector, relative_tolerance=rel_tol,
    #                     epi_dict=epi_dict)
    #plt.savefig(path+'/tol_{}_total_cone_figure.png'.format(str(rel_tol).replace('.', '_')), dpi=600)
    #plt.show()
    selection_vector = np.loadtxt(path+'/tol_0_25_selection_vector.txt')
    selection_vector = np.array(selection_vector, dtype=bool)
    config_array = np.loadtxt(path+'/temporary_results.txt', usecols=[0, 1, 2])
    draw_prior_posterior_distributions(configuration_array=config_array, selection_vector=np.array(selection_vector, dtype=bool),
                                       path=path)
    plt.savefig(path+'/tol_{}_prior_posterior_distributions.png'.format(str(rel_tol).replace('.', '_')), dpi=600)
    plt.show()




if __name__ == '__main__':
    path = '../../Epidemic_forecasting_data/simulation_2020-07-31 00_19_53'
    #dataframe = load_Pypline_dataframe(path)
    #meta_data = load_simulation_configuration(path)
    confirmed, suspected = load_ebola_dataframes()
    epidemic_dict = get_epicurve_dictionnary(confirmed)

    #simulation, config, projection = get_simulation_arrays(dataframe)
    #draw_total_cone_figure(simulation, rel_tol=0.30, path=path, epi_dict=epidemic_dict, meta_data=meta_data)

    colossicus_breaker(path, rel_tol=0.25, epi_dict=epidemic_dict)


