from pandas_ods_reader import read_ods

path = "../Epidemic_forecasting_data/Ebola_SierraLeone_timeseries.ods"

sheet_names = ["lab-confirmed_database", "suspected_database"]

for sheet_name in sheet_names:
    df = read_ods(path, sheet_name)
    df.to_csv("../Epidemic_forecasting_data/{}.txt".format(sheet_name))

