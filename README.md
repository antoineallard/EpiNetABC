# probabilistic_epidemic_forecasting
Projet d'inférence épidémiologique

## simulation.py
Code principal pour la construction de la classe Simulation, cette dernière permettant de calculer une trajectoire épidémiologique sur une période donnée et ce, pour des couples de variables R_0, k et sigma.
\n
Basé sur __https://github.com/jriou/wcov__.

## projection.py
Permet de faire une estimation de la taille finale de l'épidémie.

## simulation_launcher.py
Permet de lancer en quelques lignes de code des simulations et projections utilisant les deux autres scripts ci-hauts mentionnés, sauvegarde les résultats __\~/../Epidemic_forecasting_data/simulation_DATETIME.txt__ et le dictionnaire de configuration __\~/../Epidemic_forecasting_data/configuration.pickle__

## analysis.py
Permet de faire des graphiques. 
