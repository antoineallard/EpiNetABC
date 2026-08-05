# EpiNetABC

Python code for early epidemic parameters inference using Approximate Bayesian Computation (ABC).

This code was primarily used to infer the epidemic parameters associated with the 2014-2016 Ebola Virus Disease (EVD) epidemic in Sierra Leone and the 2026 Bundibugyo Virus Disease (BVD) in the Democratic Republic of the Congo.
See the `examples` directory for further details.

To rerun the simulations
```zsh
# Set up the Python environment
uv sync

# Run the simulations
cd examples/<evd2014 or bvd2026>
uv run run-simulations.py

# Compile the results
uv run combine-simulation-results.py
uv run refine-results.py
uv run refine-results-for-sensitivity-analysis.py
```

Further details can be found in the previous [README](https://github.com/antoineallard/EpiNetABC/blob/main/README-old.md) of this project.

**Reference**<br>
Network epidemiology of Ebola epidemics<br>
L. Hébert-Dufresne, J.-G. Young, J. Bedson, L. Skrip, D. Pedi, M. F. Jalloh, B. Raulier, O. Lapointe-Gagné, A. Jambai, A. Allard and B. M. Althouse<br>
[arXiv:2111.08686](https://arxiv.org/abs/2111.08686)
