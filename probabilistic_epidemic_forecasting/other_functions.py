import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import seaborn as sns
import pandas as pd
import matplotlib.dates as mdates
import mpmath as mpm
import scipy as sc
import time


def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt", "combined_database.txt"]
    path = "../Epidemic_forecasting_data/"

    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    combined_df = pd.read_csv(path+sheets[2])

    return confirmed_df, suspected_df, combined_df


def get_epicurve(dataframe):
    '''
    Takes a dataframe containing epidemic data and returns the epicurve, and the epicurve_dict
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
    return epicurve, epicurve_dictionnary


def get_simulation_arrays_from_dataframe(dataframe, n_params):
    '''
    Takes the dataframe containing all information and splits it in three: simulated epicurve, infered parameters and prediction

    Params: dataframe: complete dataframe, n_params: number of variable parameters
    '''
    data_array = dataframe.to_numpy()
    simulation_results_array = data_array[:, n_params:-1]
    configuration_array = data_array[:, :n_params]
    prediction_array = data_array[:, -1]
    return simulation_results_array, configuration_array, prediction_array


def draw_prior_posterior_distributions(prior_configuration_array, posterior_configuration_array, param_names):
    '''
    Generates figure showing prior and posterior distributions of parameters

    params: prior_config_array, osterior_configuration_array, param_names(list): contains param_names(str)
    '''
    fig, ax = plt.subplots(2, len(param_names), figsize=(9, 7))
    colors = ['#1a10ae', '#db0073', '#ff743a', '#edde55']
    ax[0, 0].set_ylabel('PRIOR', fontsize=20)
    ax[1, 0].set_ylabel('POSTERIOR', fontsize=20)
    for index, param in enumerate(param_names):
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


def draw_tolerance_windows(tolerances, real_epicurve):
    '''
    adds tolerance windows to ABC_figure

    Params: tolerances(list): all windows of tolerances e.g [[30],[15]] meaning one evaluation at day 30 with 15% relative tolerance
    '''
    for i in range(len(tolerances[0])):
        down = (real_epicurve[tolerances[0][i]-1]-0.01 * tolerances[1][i] * real_epicurve[tolerances[0][i]-1])      # -1 because days are counted from 0
        up = ( real_epicurve[tolerances[0][i]-1] + 0.01 * tolerances[1][i] * real_epicurve[tolerances[0][i]-1])     # idem    
        plt.errorbar(tolerances[0][i]-1, real_epicurve[tolerances[0][i]-1], yerr=0.01 * tolerances[1][i] * real_epicurve[tolerances[0][i]-1], 
                        ecolor='green', alpha=0.5, elinewidth=2, fmt='none', barsabove=True, capsize=3)

def draw_ABC_figure(simulation_array, config_array, real_epicurve, param_names, max_time, tolerances, N_simul):
    '''
    Plots raw data and simulation results. y: Number of cases x:Number of days since outbreak

    Params: simulation_array, config_array: parameters, real_epicurve, param_names(list): contains param_names(str), max_time(int): total time of epidemic study,
            tolerances(list): all windows of tolerances e.g [[30],[15]] meaning one evaluation at day 30 with 15% relative tolerance, N_simul(int): total number of simulations
    '''
    fig = plt.figure(constrained_layout=True, figsize=(12, 6.75))
    gs = fig.add_gridspec(2,len(param_names))
    fig_ax1 = fig.add_subplot(gs[0, :])
    for simulation_curve in simulation_array:
        fig_ax1.plot(np.arange(max_time), simulation_curve[:max_time], alpha=0.25,  color='grey', linewidth=.25)

    fig_ax1.text(0.55, 0.85, color='grey', s='+{:d}, -{:d} % tolerance'.format(int(tolerances[1][-1]), abs(int(tolerances[1][-1]))), transform=fig_ax1.transAxes)
    fig_ax1.fill_between(np.arange(0, tolerances[0][-1]), real_epicurve[:tolerances[0][-1]]*(tolerances[1][-1]/100+1),
                         real_epicurve[:tolerances[0][-1]]*(1-tolerances[1][-1]/100), color='turquoise')
    draw_tolerance_windows(tolerances, real_epicurve)
    fig_ax1.set_title('{:d} retained trajectories \n out of {:d} '.format(np.shape(simulation_array)[0], N_simul))
    fig_ax1.set_ylabel('Cases')
    fig_ax1.set_xlabel('Days since outbreak', labelpad=-5)

    colors = ['#1a10ae', '#db0073', '#ff743a', '#edde55', '#1a10ae']
    for index, param in enumerate(param_names):
        fig_ax_param = fig.add_subplot(gs[1, index])
        param_post_distr = np.array(config_array[:, index], dtype=float)
        sns.kdeplot(param_post_distr, shade=True, cut=0, ax=fig_ax_param, color=colors[index])
        sns.rugplot(param_post_distr, ax=fig_ax_param, color='grey')
        fig_ax_param.set_xlabel(param)

def relaxation_method(func, u_0=None):
    '''
    relaxation algorithm to find roots of function

    Params: func: python functions (most likely the same function with different parameters), u_0(array): contains all initial values
    '''
    u = u_0
    u_i = func(u_0)
    print('fct func_u0 = ', u_i)
    while (not np.isclose(u, u_i, rtol=0, atol=1e-10)):
        u = u_i
        u_i = func(u)
    return u

def relaxation_for_arrays(func, u_0=None):
    '''
    Relaxation algorithm to find root of function

    Params: func: python functions (most likely the same function with different z), u_0(array): contains all initial values

    Returns: a root of func
    '''
    u = u_0
    u_i = func(u_0)
    while (not np.allclose(u.astype(complex), u_i.astype(complex), rtol=1e-08, atol=1e-10)):
        u = u_i
        u_i = func(u)
    return u_i

def Li(n, x): # nth polylogarithm of x
    if type(x) == np.float64:
        result = complex(str(mpm.polylog(n, x)).replace(' ', ''))
    else:
        if np.amax(np.abs(np.log(x))) > 5 or np.isclose(a=n, b=round(n), atol=0.0001):
            result = [complex(str(mpm.polylog(n, x_i)).replace(' ', '')) for x_i in x]
        else:
            result = [polylog_ext(order=n, z=x_i) for x_i in x]
    return np.array(result)

def polylog_ext(order, z):
    p = order
    omega = np.complex(np.log(np.abs(z)), np.angle(z))
    k_i = np.arange(100)
    result_i = (sc.zeta(p - k_i) * omega** k_i) / mpm.factorial(k_i)
    sum = np.sum(result_i)
    Li_p_z = sum + sc.gamma(1-p) * (-omega)**(p-1)
    return Li_p_z
