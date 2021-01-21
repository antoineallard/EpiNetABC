# Probabilistic Epidemic Forecasting
Python package for early epidemic paramater inference using Approximate Bayesian Computation (ABC). 

It can also be used to create contagion networks and evaluate the giant componant and the secondary componants.

## Installation

Download zip file and use the package manager [pip](https://pip.pypa.io/en/stable/) to install package.
```bash
 pip3 install [path/to/extracted/zip]
```
## simulation.py
Code principal pour la construction de la classe Simulation, cette dernière permettant de calculer une trajectoire épidémiologique sur une période donnée et ce, pour des couples de variables R_0, k et sigma.
Basé sur __https://github.com/jriou/wcov__.

## projection.py
Permet de faire une estimation de la taille finale de l'épidémie.

## simulation_launcher.py
Permet de lancer en quelques lignes de code des simulations et projections utilisant les deux autres scripts ci-hauts mentionnés, sauvegarde les résultats __\~/../Epidemic_forecasting_data/simulation_DATETIME.txt__ et le dictionnaire de configuration __\~/../Epidemic_forecasting_data/configuration.pickle__

## analysis.py
Permet de faire des graphiques. 

## References
Hébert-Dufresne Laurent, Althouse Benjamin M., Scarpino Samuel V. and Allard Antoine 
2020 Beyond R0: heterogeneity in secondary infections and probabilistic epidemic forecasting J. R. Soc. Interface.1720200393
__http://doi.org/10.1098/rsif.2020.0393__

M. E. J. Newman, S. H. Strogatz, and D. J. Watts 2001 Random graphs with arbitrary degree distributions and their applications Phys. Rev. E 64, 026118

Julien Riou and Christian L. Althaus. Pattern of early human-to-human transmission of wuhan 2019novel coronavirus (2019-ncov), december 2019 to january 2020.Eurosurveillance, 25(4), 2020.

Sunnåker M, Busetto AG, Numminen E, Corander J, Foll M, et al. (2013) Approximate Bayesian Computation. PLOS Computational Biology 9(1): e1002803. __https://doi.org/10.1371/journal.pcbi.1002803__