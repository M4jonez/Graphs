from scipy.io import mmread
import networkx as nx
import statistics
import matplotlib.pyplot as plt
import community as community_louvain
from networkx.algorithms.community import modularity
from networkx.algorithms.community import greedy_modularity_communities

matrix = mmread("web-edu.mtx")
edges = list(zip(matrix.row, matrix.col)) #Konwersja do listy krawędzi
G = nx.Graph()
G.add_edges_from(edges)

n = G.number_of_nodes() #liczba węzłów
e = G.number_of_edges() #liczba krawędzi


#Model Erdos-Renyi (ER) (G(n,m)) - sieć losowa
G = nx.gnm_random_graph(n=n, m=e)


#Modularność - moc powiązania wewnątrz (max) i między (min) grupami
#Wysoka modularność = dużo krawędzi wewnątrz grup, mało między grupami



#ALGORYTMY

#Louvain
#przeniesienie węzła do grupy (max zmiana mod), nowy graf - grupy to super wierzchołki

louvain_partition = community_louvain.best_partition(G)

mod_louvain = community_louvain.modularity(louvain_partition, G)
num_louvain = len(set(louvain_partition.values()))

grouped = {}
for node, group in louvain_partition.items():
    if group not in grouped:
        grouped[group] = []
    grouped[group].append(node)

pos = nx.spring_layout(G)
cmap = plt.cm.gist_ncar
colors = [cmap(i / max(louvain_partition.values())) for i in louvain_partition.values()]

plt.figure(figsize=(15, 12))
nx.draw_networkx_nodes(G, pos, node_size=200, node_color=colors, edgecolors='black')
nx.draw_networkx_edges(G, pos, alpha=0.7)
plt.title("Louvain")
plt.show()

coe_louvain = []
for community in set(louvain_partition.values()):
    nodes_in_community = [node for node in louvain_partition if louvain_partition[node] == community]
    subgraph = G.subgraph(nodes_in_community)
    coe_louvain.append(nx.average_clustering(subgraph))
avg_louvain = statistics.mean(coe_louvain)

com_louvain = [[int(x) for x in group] for group in grouped.values()]
print("Louvain")
print("Modułowość:", mod_louvain)
print("Średni współczynnik grupowania:", avg_louvain)
print("Liczba grup:", num_louvain)
print("Grupy:", com_louvain, "\n")




#Label Propagation
#każdy węzeł unikalna etykieta, zmienia etykietę na najczęstszą w sąsiedztwie, stop jak brak zmian

communities = list(nx.community.label_propagation_communities(G))

num_label = len(communities)
mod_label = modularity(G, communities)

node_community_map = {}
for idx, community in enumerate(communities):
    for node in community:
        node_community_map[node] = idx
cmap = plt.cm.gist_rainbow
colors = [cmap(i / num_label) for i in range(num_label)]
node_colors = [colors[node_community_map[node]] for node in G.nodes()]

pos = nx.spring_layout(G)
plt.figure(figsize=(10, 8))
nx.draw_networkx_nodes(G, pos, node_size=200, node_color=node_colors, edgecolors='black')
nx.draw_networkx_edges(G, pos, alpha=0.5)
plt.title("Label Propagation")
plt.show()

coe_label = []
for community in communities:
    subgraph = G.subgraph(community)
    coe_label.append(nx.average_clustering(subgraph))
avg_label = statistics.mean(coe_label)

com_label = [[int(x) for x in s] for s in communities]
print("Label Propagation")
print("Modułowość:", mod_label)
print("Średni współczynnik grupowania:", avg_label)
print("Liczba grup:", num_label)
print("Grupy:", com_label, "\n")




#Greedy Modularity (Clauset-Newman-Moore)
#łaczy grupy dające największy wzrost modularności, koniec kiedy brak wzrostu

communities = list(greedy_modularity_communities(G))

num_greedy = len(communities)
mod_greedy = modularity(G, communities)

node_color_map = {}
for idx, community in enumerate(communities):
    for node in community:
        node_color_map[node] = idx
cmap = plt.cm.gist_rainbow
colors = [cmap(node_color_map[node] / num_greedy) for node in G.nodes()]

plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)
nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=200, edgecolors='darkblue')
nx.draw_networkx_edges(G, pos, alpha=0.5)
plt.title("Greedy Modularity (Clauset-Newman-Moore)")
plt.show()

coe_greedy = []
for community in communities:
    subgraph = G.subgraph(community)
    coe_greedy.append(nx.average_clustering(subgraph))
avg_greedy = statistics.mean(coe_greedy)

com_greedy = [[int(x) for x in s] for s in communities]
print("Greedy Modularity (Clauset-Newman-Moore)")
print("Modułowość:", mod_greedy)
print("Średni współczynnik grupowania:", avg_greedy)
print("Liczba grup:", num_greedy)
print("Grupy:", com_greedy, "\n")



#WYKRESY

#modułowości
x = ["Louvain", "Greedy Modularity", "Label Propagation"]
y = [mod_louvain, mod_greedy, mod_label]
plt.bar(x, y)
plt.ylim(top=1, bottom=0.8)
plt.title("Modułowość")
plt.show()

#współczynniki grupowania
x = ["Louvain", "Greedy Modularity", "Label Propagation"]
y = [avg_louvain, avg_greedy, avg_label]
plt.bar(x, y)
plt.title("Średnie współczynniki grupowania")
plt.show()

#rozkłady wielkości grup
grpsLouvain = [len(i) for i in com_louvain]
grpsLabel = [len(i) for i in com_label]
grpsGreedy = [len(i) for i in com_greedy]

plt.subplot(3, 1, 1)
plt.hist(grpsLabel, density=True, bins=20)
plt.title("Label Propagation")

plt.subplot(3, 1, 2)
plt.hist(grpsLouvain, density=True, bins=20)
plt.title("Louvain")

plt.subplot(3, 1, 3)
plt.hist(grpsGreedy, density=True, bins=20)
plt.title("Greedy Modularity")
plt.show()