import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
    for row in dataframe.itertuples():
        if include_projection:
            line_color = colormap(row[-1])
        else:
            line_color = 'grey'
        ax.semilogy(x_axis, row[6:-1], color=line_color, linewidth=0.5)
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(vmin=0, vmax=1))
    plt.colorbar(sm)
    plt.ylabel("Number of cases")
    plt.xlabel("Days")
    plt.title("Epicurve obtained with Pypeline code" )
    plt.savefig('{}/epicuvre.png'.format(path), dpi=600)
    plt.show()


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
    path = 'simulation_2020-06-18 19_17_44'
    py_data_frame = load_Pypline_dataframe(path)
    py_graph_cumulative_epidemic_curve(py_data_frame, path)


