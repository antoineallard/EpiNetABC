import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as transforms
from scipy.stats import norm, beta, gamma
import pandas as pd
import pickle
import seaborn as sns
import json

from in_range_data_selector import asymmetric_selector
from small_size_comp_distribution import compile_and_draw_small_component_distr, compute_undirected_distribution,\
    compute_directed_distribution, compute_undirected_special_NBinom_distribution

plt.rcParams["legend.frameon"] = False
plt.rcParams["legend.fancybox"] = False
plt.rcParams["legend.fontsize"] = 'xx-small'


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


def get_simulation_arrays(dataframe, meta_data):
    data_array = dataframe.to_numpy()
    try:
        n_params = len(meta_data['params'])
    except:
        n_params = 3
    print(n_params)
    simulation_results_array = data_array[:, n_params+1:]
    configuration_array = data_array[:, 1:n_params+1]
    prediction_array = data_array[:, -3:]
    return simulation_results_array, configuration_array, prediction_array


def draw_ABC_figure(simulation_array, config_array, projection_array, epi_dict, meta_data, up_tol=None, down_tol=None,  rel_tol=None):
    if rel_tol:
        up_tol = down_tol = rel_tol
    ebola_epicurve = np.array([epi_dict[key] for key in epi_dict.keys()])
    fig = plt.figure(constrained_layout=True, figsize=(12, 6.75))
    gs = fig.add_gridspec(2, len(meta_data['params']))
    fig_ax1 = fig.add_subplot(gs[0, :])
    for simulation_curve in simulation_array:
        fig_ax1.plot(np.arange(meta_data['max_time']), simulation_curve[:meta_data['max_time']], alpha=0.25,  color='grey', linewidth=.25)

    fig_ax1.text(0.55, 0.85, color='grey', s='+{:d}, -{:d} % tolerance'.format(int(up_tol*100), abs(int(down_tol*100))), transform=fig_ax1.transAxes)
    fig_ax1.fill_between(np.arange(meta_data['max_time']), ebola_epicurve[:meta_data['max_time']]*(up_tol+1),
                         ebola_epicurve[:meta_data['max_time']]*(down_tol+1), color='turquoise')
    fig_ax1.set_title('{:d} retained trajectories \n out of {:d} '.format(np.shape(simulation_array)[0], meta_data['N_simulations']))
    fig_ax1.set_ylabel('Cases')
    fig_ax1.set_xlabel('Days since outbreak', labelpad=-5)

    colors = ['#1a10ae', '#db0073', '#ff743a', '#edde55']
    for index, param in enumerate(meta_data['params']):
        fig_ax_param = fig.add_subplot(gs[1, index])
        param_post_distr = np.array(config_array[:, index], dtype=float)
        sns.kdeplot(param_post_distr, shade=True, cut=0, ax=fig_ax_param, color=colors[index])
        sns.rugplot(param_post_distr, ax=fig_ax_param, color='grey')
        fig_ax_param.set_xlabel(param)
        fig_ax_param.set_yticks([])

    #fig_ax5 = fig.add_subplot(gs[2, 0])
    #sns.kdeplot(projection_array[:, 0], shade=True, color='red', ax=fig_ax5, cut=0)
    #fig_ax5.set_xlabel(r'Undirected projection')
    #fig_ax5.get_yaxis().set_ticks([])

    #fig_ax6 = fig.add_subplot(gs[2, 1])
    #Poisson_Poisson_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 1]])
    #for index, a_value in enumerate(Poisson_Poisson_projection[0, :, 0]):
    #    sns.kdeplot(Poisson_Poisson_projection[:, index, 2], ax=fig_ax6, cut=0)
    #fig_ax6.set_xlabel('Directed Poiss-Poiss \n projection')
    #fig_ax6.get_yaxis().set_ticks([])

    #fig_ax7 = fig.add_subplot(gs[2, 2])
    #Poisson_NBinom_projection = np.array([json.loads(prediction) for prediction in projection_array[:, 2]])
    #for index, a_value in enumerate(Poisson_NBinom_projection[0, :, 0]):
    #    sns.kdeplot(Poisson_NBinom_projection[:, index, 2], label='a={}'.format(a_value), ax=fig_ax7, cut=0)
    #fig_ax7.set_xlabel('Directed Poiss-NBinom \n projection')
    #fig_ax7.get_yaxis().set_ticks([])


def draw_R0_dispersion_jointplot(post_config_array, color):
    R0 = post_config_array[:, 0]
    dispersion_parameter = post_config_array[:, 1]
    sns.jointplot(R0, dispersion_parameter, kind='hex', xlim=(0.5, 3.0), ylim=(0, 0.6), color=color)
    plt.ylabel('k')
    plt.xlabel(r'$R_0$')


def draw_prior_posterior_distributions(prior_configuration_array, posterior_configuration_array, meta_data):
    fig, ax = plt.subplots(2, len(meta_data['params']), figsize=(9, 7))
    colors = ['#1a10ae', '#db0073', '#ff743a', '#edde55']
    ax[0,0].set_ylabel('PRIOR', fontsize=20)
    ax[1,0].set_ylabel('POSTERIOR', fontsize=20)
    for index, param in enumerate(meta_data['params']):
        prior_distr, post_distr = prior_configuration_array[:, index], posterior_configuration_array[:, index]
        medians = [np.median(prior_distr), np.median(post_distr)]
        sns.kdeplot(prior_distr, shade=True, ax=ax[0, index], cut=0, alpha=0.50, color=colors[index])
        sns.kdeplot(post_distr, shade=True, ax=ax[1, index], cut=0, color=colors[index])
        ax[0, index].set_title(param, fontsize=20)
        for _index, median in enumerate(medians):
            ax[_index, index].axvline(x=median, linestyle='--', color='grey')
            ax[_index, index].text(x=median + median * 0.1, y=0.9, s=r'$\tilde{x}$' + '={:.2f}'.format(median),
                transform=transforms.blended_transform_factory(ax[_index, index].transData, ax[_index, index].transAxes))
            ax[_index, index].set_yticks([])


if __name__ == '__main__':
    path = '../Epidemic_forecasting_data/simulation_2020-09-03 14_30_16'

    meta_data = load_simulation_configuration(path)
    confirmed, suspected = load_ebola_dataframes()
    epidemic_dict = get_epicurve_dictionnary(confirmed)
    print(meta_data)
    up_tolerance, down_tolerance = 0.30, -0.05
    n_evaluations = 2

    color = 'orange'

    new_path = asymmetric_selector(path, up_tol=up_tolerance, down_tol=down_tolerance, n_eval=n_evaluations)
    #new_path = path+'/tol_0_3_simulation_results.txt'
    simulation, post_config, projection = get_simulation_arrays(dataframe=load_dataframe(complete_path=new_path), meta_data=meta_data)
    print(simulation.shape)
    #draw_R0_dispersion_jointplot(post_config_array=post_config, color=color)
    #plt.savefig(path+'/tol_{}_joint_plot_.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance                                                                             *100))), dpi=600)
    #plt.show()

    #prior_config = np.loadtxt(path+'/explored_parameters.txt')
    #draw_prior_posterior_distributions(prior_configuration_array=prior_config, posterior_configuration_array=post_config, meta_data=meta_data)
    #plt.savefig(path+'/tol_{}_prior_posterior_distr.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance*100))), dpi=600)
    #plt.show()

    draw_ABC_figure(simulation_array=simulation, config_array=post_config, projection_array=projection,
                         up_tol=up_tolerance, down_tol=down_tolerance, epi_dict=epidemic_dict, meta_data=meta_data)
    plt.savefig(path+'/tol_{}_ABC_.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance*100))), dpi=600)
    plt.show()

    #perc = compile_and_draw_small_component_distr(post_config, 256, color, computation_func=compute_undirected_distribution, meta_data=meta_data)
    #filename = path + "/tol_{}_undirected_scndry_components_distr_perc.txt".format(str(int(up_tolerance * 100)) + str(int(down_tolerance * 100)))
    #np.savetxt(filename, np.hstack((np.arange(perc.shape[1]).reshape(perc.shape[1],1), perc.T)), header='Component size    2.5     25     50     75     97.5    mean', delimiter='    ')
    #plt.savefig(path+'/tol_{}_undirected_scndry_components_distr_perc.png'.format(str(int(up_tolerance*100))+str(int(down_tolerance*100))), dpi=600)
    #plt.show()

    #perc = compile_and_draw_small_component_distr(post_config, 1024, color, computation_func=compute_undirected_special_NBinom_distribution, meta_data=meta_data)
    #filename = path + "/tol_{}_undirected_special_scndry_components_distr_perc.txt".format(str(int(up_tolerance * 100)) + str(int(down_tolerance * 100)))
    #np.savetxt(filename, np.hstack((np.arange(perc.shape[1]).reshape(perc.shape[1], 1), perc.T)), header='Component size    2.5     25     50     75     97.5    mean', delimiter='    ')
    #plt.savefig(path + "/tol_{}_undirected_special_scndry_components_distr_perc.png".format(str(int(up_tolerance * 100)) + str(int(down_tolerance * 100))), dpi=600)
    #plt.show()

    #perc = compile_and_draw_small_component_distr(post_config, 256, color, computation_func=compute_directed_distribution, meta_data=meta_data)
    #filename = path+"/a_100_tol_{}_directed_scndry_components_distr_perc.txt".format( str(int(up_tolerance * 100)) + str(int(down_tolerance * 100)))
    #np.savetxt(filename, np.hstack((np.arange(perc.shape[1]).reshape(perc.shape[1], 1), perc.T)), header='Component size    2.5     25     50     75     97.5    mean', delimiter='    ')
    #plt.savefig(path + "/a_100_tol_{}_directed_scndry_components_distr_perc.png".format(str(int(up_tolerance * 100)) + str(int(down_tolerance * 100))), dpi=600)
    #plt.show()

