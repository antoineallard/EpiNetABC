from pathlib import Path
import json
import pickle
import shutil


def merge_files(dirs, filename="refined_simulation_results.txt", output_dir="results"):
    """
    Concatenate `filename` from each directory in `dirs` into a single file
    under `output_dir`, keeping only one header line (from the first file
    found).

    Returns the Path to the merged output file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    sources = [Path(d) / filename for d in dirs]
    sources = [p for p in sources if p.is_file()]

    if not sources:
        raise FileNotFoundError(f"No '{filename}' found in any of the given directories")

    with output_path.open("wb") as outfile:
        header_written = False
        for src in sources:
            with src.open("rb") as infile:
                first_line = infile.readline()
                if not header_written:
                    outfile.write(first_line)
                    header_written = True
                # Stream the rest of the file in large chunks (default 64KB
                # buffer) instead of reading it fully into memory.
                shutil.copyfileobj(infile, outfile)

    return output_path


def merge_config(
    dirs,
    pickle_config_filename="config_dict.pickle",
    json_config_filename="config_dict.json",
    output_dir="results",
    overrides=None,
):
    """
    Combine per-directory `config-dict.pickle` files into one config for the
    merged results: starts from the first directory's config, then sums
    "N_simulations" across the rest (the field that actually changes when
    you pool independent simulation batches together). Everything else is
    assumed identical across configs and is taken as-is from the first one.

    `overrides` lets you set/replace fields on the merged config afterwards
    (e.g. updated paths that should point at the merged output rather than
    the original per-directory locations).

    Returns the merged configuration dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dirs = [d for d in dirs if (Path(d) / pickle_config_filename).is_file()]
    if not dirs:
        raise FileNotFoundError(f"No '{pickle_config_filename}' found in any of the given directories")

    with open(Path(dirs[0]) / pickle_config_filename, "rb") as f:
        configuration = pickle.load(f)

    for d in dirs[1:]:
        with open(Path(d) / pickle_config_filename, "rb") as f:
            meta_data = pickle.load(f)
            configuration["N_simulations"] += meta_data["N_simulations"]

    if overrides:
        configuration.update(overrides)

    with open(output_dir / pickle_config_filename, "wb") as f:
        pickle.dump(configuration, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(output_dir / json_config_filename, "w") as f:
        json.dump(configuration, f, indent=2)

    return configuration


if __name__ == "__main__":
    # Same set of simulation directories as before, just found with
    # pathlib instead of the glob module.
    dirs = list(Path("raw-results").glob("simulations_bdbv2026_NBinom_default_p0_*"))

    merged_results = merge_files(dirs)
    print(f"Merged {len(dirs)} directories' results into {merged_results}")

    merged_config = merge_config(
        dirs,
        overrides={
            "path": "results",
            "data_path": "data/confirmed-cases.csv",
            "folder_path": "",
            "folder_name": "",
        },
    )
    print(f"Combined N_simulations = {merged_config['N_simulations']}")