import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib import cm


def invert_cumsum(array):
    array[1:] -= array[:-1].copy()
    return array


def load_Pypline_dataframe(path):
    dataframe = pd.read_csv('{}/simulation_results.txt'.format(path))
    return dataframe


def load_R_dataframe(simulation_name=None):
    dataframe = pd.read_csv('../wcov-master/code/wcov_sims_2020-01-22_NA_3.txt')
    return dataframe


def py_graph_cumulative_epidemic_curve(dataframe, path, include_projection=True):
    colormap = plt.cm.get_cmap('cividis')
    x_axis = np.arange(0, 90)
    fig, ax = plt.subplots()
    for i, row in tqdm(enumerate(dataframe.itertuples())):
        if include_projection:
            line_color = colormap(row[-1])
        elif i == 100000:
            plt.show()
        else:
            line_color = 'grey'

        #ax.semilogy(x_axis, row[5:-3], color=line_color, linewidth=0.5)
        ax.semilogy(x_axis, row[5:-1], color=line_color, linewidth=0.5)
    if include_projection:
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=0, vmax=1))
        col = plt.colorbar(sm)
        col.set_label(r'Proportion of infected population R($\infty$)')
    plt.ylabel("Number of cases")
    plt.xlabel("Days")
    plt.savefig('{}/epicuvre.png'.format(path), dpi=600)
    plt.show()


def graph_cumulative_epidemic_curve_selected_variable_couples(dataframe,
                                                              path,
                                                              targeted_range,
                                                              include_projection=True):
    colormap = plt.cm.get_cmap('cividis')
    x_axis = np.arange(0, 90)
    fig, axs = plt.subplots(1, 2, figsize=(12, 8))

    couples_in_range = []
    R_infinity_in_range = []

    for row in dataframe.itertuples():
        if include_projection:
            line_color = colormap(row[-1])
        else:
            line_color = 'grey'

        if targeted_range[0] < row[-2] < targeted_range[1]:
            brightness = 1
            couples_in_range.append(row[1:])
            R_infinity_in_range.append(row[-1])
        else:
            brightness = 0.05

        axs[0].semilogy(x_axis, row[5:-1], color=line_color, linewidth=0.5, alpha=brightness)
    if include_projection:
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=0, vmax=1))
        col = plt.colorbar(sm, ax=axs[0])
        col.set_label(r'Proportion of infected population R($\infty$)')
    axs[0].set_xlabel('Number of cases')
    axs[0].set_ylabel('Days')

    axs[1].hist(R_infinity_in_range, bins=np.linspace(0, 1, 10), color='lightblue')
    axs[1].set_ylabel('Frequence')
    axs[1].set_xlabel(r'$R(\infty)$')

    plt.savefig('{}/in_range_couple_data_{}_to_{}.png'.format(path, targeted_range[0], targeted_range[1]), dpi=600)
    plt.show()
    in_range_couple_dataframe = pd.DataFrame(data=couples_in_range, columns=dataframe.columns)
    in_range_couple_dataframe.to_csv('{}/in_range_couple_data_{}_to_{}.txt'.format(path, targeted_range[0], targeted_range[1]))


def R_graph_cumulative_epidemic_curve(dataframe):
    x_axis = np.arange(0, 90)
    fig, ax = plt.subplots()
    for row in dataframe.itertuples():
        ax.semilogy(x_axis, row[7:-2], color='gray', linewidth=0.5)
    plt.ylabel("Number of cases")
    plt.xlabel("Days")
    plt.title("Epicurve obtained with Riou's code")
    plt.savefig("Riou_epicurve.png")
    plt.show()


if __name__ == "__main__":
    path = '../../Epidemic_forecasting_data/simulation_2020-07-30 17_30_40'
    py_data_frame = load_Pypline_dataframe(path)

    #graph_cumulative_epidemic_curve_selected_variable_couples(py_data_frame, path, targeted_range=[2500, 10000],
                                                              #include_projection=False)

    py_graph_cumulative_epidemic_curve(py_data_frame, path, include_projection=False)