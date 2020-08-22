import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import nbinom

R0, k = 1.5, .1

prob_p = k /(k + R0)

degree_seq = nbinom.rvs(n=k, p=prob_p, size = 100)

G = nx.configuration_model(degree_seq)
Gcc = sorted(nx.connected_components(G), key=len, reverse=True)
G0 = G.subgraph(Gcc[0])
pos = nx.random_layout(G)
nx.draw(G, pos=pos, node_color='mediumseagreen')
nx.draw(G0, pos=pos, node_color='orange')
plt.savefig('giant_componant_example_network.png', dpi=600)
plt.show()

