import random
import numpy as np
import networkx as nx
from scipy.io import mmread
import matplotlib.pyplot as plt
from collections import Counter
import community as community_louvain
import statistics
from networkx.algorithms.community import modularity
from networkx.algorithms.community import greedy_modularity_communities


matrix = mmread("web-edu.mtx")
edges = list(zip(matrix.row, matrix.col)) #Konwersja do listy krawędzi
G = nx.Graph()
G.add_edges_from(edges)

n = G.number_of_nodes() #liczba węzłów
e = G.number_of_edges() #liczba krawędzi
m = max(1, round(e/n)+1)

#Generowanie BA
'''Barabasi = nx.barabasi_albert_graph(n=n, m=m)
print(Barabasi.number_of_edges())
edges_to_remove = Barabasi.number_of_edges() - e
if edges_to_remove > 0: #usuwanie krawędzi, żeby zgadzała się ich liczba
    edges = list(Barabasi.edges())
    edges_to_remove_list = random.sample(edges, edges_to_remove)
    Barabasi.remove_edges_from(edges_to_remove_list)

nx.write_edgelist(Barabasi, "barabasi.txt", data=False)
'''
#AWARIE

#Usuwanie Hubów
'''bezHub = G.copy()
degrees = dict(G.degree())
threshold = np.percentile(list(degrees.values()), 90)
hubs = [node for node, deg in degrees.items() if deg > threshold]
bezHub.remove_nodes_from(hubs)
nx.write_edgelist(bezHub, "grafBezHub.txt", data=False)'''

#Usuwanie 5 węzłów o największym betweenness
bezBet = G.copy()
k = 10
betweenness = nx.betweenness_centrality(bezBet)
top_nodes = sorted(betweenness, key=betweenness.get, reverse=True)[:k]
bezBet.remove_nodes_from(top_nodes)
nx.write_edgelist(bezBet, "grafBezBet.txt", data=False)