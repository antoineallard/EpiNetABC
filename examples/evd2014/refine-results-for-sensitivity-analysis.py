import os
import sys
sys.path.insert(1, '../..')

from epinetabc.refine_results import PostProd, refine_tolerance, load_config_dict

folder_path = 'results'
raw_path = 'data/lab-confirmed_database.txt'
simulation_path = folder_path + '/refined_simulation_results.txt'
new_path = folder_path + '/evd2014-abc-trajectories'



suffix = '-sensitivity-analysis-every-45-days-error-30'
tol = {45:(30,30), 90:(30,30)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-45-days-error-15'
tol = {45:(15,15), 90:(15,15)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")



suffix = '-sensitivity-analysis-every-30-days-error-30'
tol = {30:(30,30), 60:(30,30), 90:(30,30)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-30-days-error-15'
tol = {30:(15,15), 60:(15,15), 90:(15,15)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-15-days-error-30'
tol = {15:(30,30), 30:(30,30), 45:(30,30), 60:(30,30), 75:(30,30), 90:(30,30)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-15-days-error-15'
tol = {15:(15,15), 30:(15,15), 45:(15,15), 60:(15,15), 75:(15,15), 90:(15,15)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-10-days-error-30'
tol = {10:(30,30), 20:(30,30), 30:(30,30), 40:(30,30), 50:(30,30), 60:(30,30), 70:(30,30), 80:(30,30), 90:(30,30)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")


suffix = '-sensitivity-analysis-every-10-days-error-15'
tol = {10:(15,15), 20:(15,15), 30:(15,15), 40:(15,15), 50:(15,15), 60:(15,15), 70:(15,15), 80:(15,15), 90:(15,15)}

refine_tolerance(raw_path, new_path + suffix + '.txt', simulation_path, tol)
config_dict = load_config_dict(folder_path)
postprod = PostProd(config_dict, new_path + suffix + '.txt')
# postprod.refined_dataframe = pd.read_csv(new_path + suffix + '.txt').iloc[: , 1:]
postprod.compute_and_draw_small_size_components_distributions(color='blue', s_max=100, normalized=True, fig_name="ecd2014-abc-small-components" + suffix)
os.remove(folder_path + '/' + "ecd2014-abc-small-components" + suffix + '.png')
print("")