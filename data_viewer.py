import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as transforms
import pandas as pd
import pickle
import seaborn as sns
from tqdm import tqdm
import json
from in_range_data_selector import asymmetric_selector


def load_dataframe(path=None, rel_tol=None, complete_path=None):
    if complete_path:
        dataframe = pd.read_csv(complete_path)
    else:
        dataframe = pd.read_csv('{}/tol_{}_simulation_results.txt'.format(path, str(rel_tol).replace('.', '_')))
    return dataframe


def load_simulation_configuration(path):
    with open('{}/configuration.pickle'.format(path), 'rb') as file:
        meta_data = pickle.load(file)
    return meta_data


def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt"]
    path = "../Epidemic_forecasting_data/"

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
    simulation_results_array = data_array[:, 4:-3]
    configuration_array = data_array[:, 1:4]
    prediction_array = data_array[:, -3:]
    return simulation_results_array, configuration_array, prediction_array


def draw_ABC_figure(simulation_array, config_array, projection_array,epi_dict, meta_data, up_tol=None, down_tol=None,  rel_tol=None):
    if rel_tol:
        up_tol = down_tol = rel_tol
    ebola_epicurve = np.array([epi_dict[key] for key in epi_dict.keys()])
    fig = plt.figure(constrained_layout=True, figsize=(12, 6.75))
    gs = fig.add_gridspec(3, 3)
    fig_ax1 = fig.add_subplot(gs[0, :])

    for simulation_curve in simulation_array:
        fig_ax1.plot(np.arange(90), simulation_curve[:90], alpha=0.5,  color='grey', linewidth=.5)

    fig_ax1.text(0.55, 0.85, color='grey', s='+{:d}, -{:d} % tolerance'.format(int(up_tol*100), abs(int(down_tol*100))), transform=fig_ax1.transAxes)
    fig_ax1.fill_between(np.arange(90), ebola_epicurve[:90]*(up_tol+1),
                         ebola_epicurve[:90]*(down_tol+1), color='turquoise')
    fig_ax1.set_title('{:d} retained trajectories \n out of {:d} '.format(np.shape(simulation_array)[0], meta_data['N_simulations']))
    fig_ax1.set_ylabel('Cases')
    fig_ax1.set_xlabel('Days since outbreak', labelpad=-5)

    fig_ax2 = fig.add_subplot(gs[1, 0])
    R0_list = config_array[:, 0]
    sns.kdeplot(R0_list, shade=True, cut=0, ax=fig_ax2, color='blue')
    sns.rugplot(R0_list, ax=fig_ax2, color='grey')
    fig_ax2.set_xlabel(r'$R_0$')

    fig_ax3 = fig.add_subplot(gs[1, 1])
    k_list = config_array[:, 1]
    sns.kdeplot(k_list, shade=True, ax=fig_ax3, cut=0, color='orange')
    sns.rugplot(k_list, ax=fig_ax3, color='grey')
    fig_ax3.set_xlabel(r'$k$')

    fig_ax4 = fig.add_subplot(gs[1, 2])
    sigma_list = config_array[:, 2]
    sns.kdeplot(sigma_list, shade=True, ax=fig_ax4, cut=0, color='green')
    sns.rugplot(sigma_list, ax=fig_ax4, color='grey')
    fig_ax4.set_xlabel(r'$\sigma$')

    fig_ax5 = fig.add_subplot(gs[2, 0])
    sns.kdeplot(projection_array[:, 0], shade=True, color='red', ax=fig_ax5, cut=0)
    fig_ax5.set_xlabel(r'Beyond $R_0$ projection')

    fig_ax6 = fig.add_subplot(gs[2, 1])
    Poisson_Poisson_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 1]])
    for index, a_value in enumerate(Poisson_Poisson_projection[0, :, 0]):
        sns.kdeplot(Poisson_Poisson_projection[:, index, 2], ax=fig_ax6, cut=0)
    fig_ax6.set_xlabel(r'Heterogeniety Poiss-Poiss projection')

    fig_ax7 = fig.add_subplot(gs[2, 2])
    Poisson_NBinom_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 2]])
    for index, a_value in enumerate(Poisson_NBinom_projection[0, :, 0]):
        sns.kdeplot(Poisson_NBinom_projection[:, index, 2], label='a={}'.format(a_value), ax=fig_ax7, cut=0)
    fig_ax7.set_xlabel(r'Heterogeniety Poiss-NBinom projection')


def draw_R0_dispersion_jointplot(post_config_array):
    R0 = post_config_array[:, 0]
    dispersion_parameter = post_config_array[:, 1]
    sns.jointplot(R0, dispersion_parameter, kind='hex', xlim=(0.5, 3.5), ylim=(0, 1.0), color='royalblue')
    plt.ylabel('k')
    plt.xlabel(r'$R_0$')


def draw_prior_posterior_distributions(prior_configuration_array, posterior_configuration_array):
    fig, ax = plt.subplots(2, 3, figsize=(9, 7))

    prior_R0, posterior_R0  = prior_configuration_array[:, 0], posterior_configuration_array[:, 0]
    prior_R0_median, posterior_R0_median = np.median(prior_R0), np.median(posterior_R0)

    prior_k, posterior_k = prior_configuration_array[:, 1], posterior_configuration_array[:, 1]
    prior_k_median, posterior_k_median = np.median(prior_k), np.median(posterior_k)

    prior_sigma, posterior_sigma = prior_configuration_array[:, 2], posterior_configuration_array[:, 2]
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


if __name__ == '__main__':
    path = '../Epidemic_forecasting_data/simulation_2020-08-02 00_17_56'
    meta_data = load_simulation_configuration(path)
    confirmed, suspected = load_ebola_dataframes()
    epidemic_dict = get_epicurve_dictionnary(confirmed)

    up_tolerance, down_tolerance = 0.30, -0.05

    new_path = asymmetric_selector(path, up_tol=up_tolerance, down_tol=down_tolerance)

    dataframe = load_dataframe(complete_path=new_path)
    simulation, post_config, projection = get_simulation_arrays(dataframe)

    #draw_R0_dispersion_jointplot(post_config_array=post_config)
    #plt.savefig(path+'/tol_{}_joint_plot_.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance
    #                                                                              *100))), dpi=600)
    #plt.show()

    prior_config = np.loadtxt(path+'/explored_parameters.txt')
    draw_prior_posterior_distributions(prior_configuration_array=prior_config, posterior_configuration_array=post_config)
    plt.savefig(path+'/tol_{}_prior_posterior_distr.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance
                                                                                  *100))), dpi=600)
    plt.show()

    #draw_ABC_figure(simulation_array=simulation, config_array=post_config, projection_array=projection,
    #                     up_tol=up_tolerance, down_tol=down_tolerance, epi_dict=epidemic_dict, meta_data=meta_data)
    #plt.savefig(path+'/tol_{}_ABC_.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance
    #                                                                              *100))), dpi=600)
    #plt.show()
