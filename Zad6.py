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

#Model Barabasi-Albert (BA)
Barabasi = nx.barabasi_albert_graph(n=n, m=m)
print(Barabasi.number_of_edges())
edges_to_remove = Barabasi.number_of_edges() - e
if edges_to_remove > 0: #usuwanie krawędzi, żeby zgadzała się ich liczba
    edges = list(Barabasi.edges())
    edges_to_remove_list = random.sample(edges, edges_to_remove)
    Barabasi.remove_edges_from(edges_to_remove_list)

#Model Erdos-Renyi (ER) (G(n,m))
Erdos = nx.gnm_random_graph(n=n, m=e)




#Porównanie
#Rozkłady stopni wierzchołków
dO = [d for n, d in G.degree()]
dB = [d for n, d in Barabasi.degree()]
dE = [d for n, d in Erdos.degree()]

fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)

axes[0].hist(dO, bins=range(min(dO), max(dO)+2), align='left', color='skyblue', edgecolor='black')
axes[0].set_xlim(0, 20)
axes[0].set_title("Sieć oryginalna")
axes[0].set_xlabel("Stopień")
axes[0].set_ylabel("Liczba wierzchołków")

axes[1].hist(dB, bins=range(min(dB), max(dB)+2), align='left', color='lightgreen', edgecolor='black')
axes[1].set_xlim(0, 20)
axes[1].set_title("Barabási–Albert")
axes[1].set_xlabel("Stopień")
axes[1].set_ylabel("Liczba wierzchołków")

axes[2].hist(dE, bins=range(min(dE), max(dE)+2), align='left', color='lightgreen', edgecolor='black')
axes[2].set_xlim(0, 20)
axes[2].set_title("Erdős–Rényi")
axes[2].set_xlabel("Stopień")
axes[2].set_ylabel("Liczba wierzchołków")

for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()


#Gęstość sieci — taka sama, bo takie same parametry
print("---PORÓWNANIE---")
densityO = nx.density(G)
densityB = nx.density(Barabasi)
densityE = nx.density(Erdos)
print("Gęstość sieci oryginalnej: ", densityO)
print("Gęstość sieci BA: ", densityB)
print("Gęstość sieci ER: ", densityE)


#Kategorie węzłów
def classify_nodes(G):
    nodes = list(G.nodes())
    degrees = dict(G.degree())
    clustering = nx.clustering(G)

    degree_values = np.array(list(degrees.values())) #hubs top 5%
    threshold_hub = np.percentile(degree_values, 95)
    hubs = {n for n, d in degrees.items() if d >= threshold_hub}

    clusters = {n for n, c in clustering.items() if c > 0.5} #clustering coefficient > 0.5

    bridge_nodes = set(nx.articulation_points(G))

    normal = set(G.nodes()) - hubs - clusters - bridge_nodes

    return {
        "hubs": len(hubs),
        "bridge_nodes": len(bridge_nodes),
        "clusters": len(clusters),
        "normal_nodes": len(normal),
    }


# Analiza dla grafów:
results = {
    "oryginalnej sieci": classify_nodes(G),
    "Barabasi-Albert": classify_nodes(Barabasi),
    "Erdos-Renyi": classify_nodes(Erdos)
}

# Drukowanie wyników
for name, res in results.items():
    print(f"\nStatystyki dla {name}:")
    print(f"  Liczba hubów:              {res['hubs']}")
    print(f"  Liczba mostów:             {res['bridge_nodes']}")
    print(f"  Liczba cluster nodes:      {res['clusters']}")
    print(f"  Liczba normal nodes:       {res['normal_nodes']}")

#Średnia długość ścieżki — BA i ER nie są spójne, więc dla największej składowej spójnej
print("Średnia długość ścieżki sieci oryginalnej: ", nx.average_shortest_path_length(G))

largest_B = max(nx.connected_components(Barabasi), key=len)
G_B = Barabasi.subgraph(largest_B).copy()
avgB = nx.average_shortest_path_length(G_B)
print("Średnia długość ścieżki sieci BA: ", avgB)

largest_E = max(nx.connected_components(Erdos), key=len)
G_E = Erdos.subgraph(largest_E).copy()
avgE = nx.average_shortest_path_length(G_E)
print("Średnia długość ścieżki sieci ER: ", avgE)


#Składowe spójne
print("\nSkładowe spójne sieci oryginalnej: ")
print("Liczba: ", nx.number_connected_components(G))
print("Ilość węzłów największej składowej: ", len(max(nx.connected_components(G), key=len)))

print("\nSkładowe spójne sieci BA: ")
print("Liczba: ", nx.number_connected_components(Barabasi))
print("Ilość węzłów największej składowej: ", len(max(nx.connected_components(Barabasi), key=len)))

print("\nSkładowe spójne sieci ER: ")
print("Liczba: ", nx.number_connected_components(Erdos))
print("Ilość węzłów największej składowej: ", len(max(nx.connected_components(Erdos), key=len)))


#Rozkład długości ścieżek
def unique_shortest_path_lengths(graph):
    lengths = []
    for i, u in enumerate(graph.nodes()):
        sp = nx.single_source_shortest_path_length(graph, u)
        for v in list(graph.nodes())[i+1:]:
            if v in sp:
                lengths.append(sp[v])
    return Counter(lengths)

dist_O = unique_shortest_path_lengths(G)
dist_GB = unique_shortest_path_lengths(G_B)
dist_GE = unique_shortest_path_lengths(G_E)

# Rysowanie wykresów jako subplots
fig, axes = plt.subplots(1, 3, figsize=(12, 10))
axes = axes.flatten()

def plot_dist(ax, dist, title):
    x, y = zip(*sorted(dist.items()))
    ax.bar(x, y, color='steelblue')
    ax.set_title(title)
    ax.set_xlabel("Długość ścieżki")
    ax.set_ylabel("Liczba par wierzchołków")
    ax.grid(True)

plot_dist(axes[0], dist_O, "Oryginalna sieć")
plot_dist(axes[1], dist_GB, "Barabasi-Albert (największy składnik)")
plot_dist(axes[2], dist_GE, "Erdos-Renyi (największy składnik)")

plt.tight_layout()
plt.show()



#Wizualizacja z właściwością wierzchołków/krawędzi
def draw_with_hubs(G, title):
    degrees = dict(G.degree())
    degree_values = np.array(list(degrees.values()))
    threshold = np.percentile(degree_values, 95)
    hubs = {n for n, d in degrees.items() if d >= threshold}

    color_map = ['red' if n in hubs else 'blue' for n in G.nodes()]
    size_map = [120 if n in hubs else 40 for n in G.nodes()]

    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(7, 6))
    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=size_map, alpha=0.8)
    nx.draw_networkx_edges(G, pos, alpha=0.4)
    plt.title(f"{title}\n(czerwone = huby, top 5%)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# Rysujemy oba grafy z hubami
draw_with_hubs(G, "Graf oryginalny")
draw_with_hubs(Barabasi, "Graf Barabási–Albert")
draw_with_hubs(Erdos, "Graf Erdős–Rényi")



#Wizualizacja grupowania
def louvain(G, nazwa):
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
    plt.show()

    coe_louvain = []
    for community in set(louvain_partition.values()):
        nodes_in_community = [node for node in louvain_partition if louvain_partition[node] == community]
        subgraph = G.subgraph(nodes_in_community)
        coe_louvain.append(nx.average_clustering(subgraph))
    avg_louvain = statistics.mean(coe_louvain)

    com_louvain = [[int(x) for x in group] for group in grouped.values()]
    print("Modułowość", nazwa,":", mod_louvain)
    print("Średni współczynnik grupowania", nazwa,":", avg_louvain)
    print("Liczba grup", nazwa,":", num_louvain, "\n")
    return com_louvain

lO = louvain(G, "sieci oryginalnej")
lB = louvain(Barabasi, "Barabasi-Albert")
lE = louvain(Erdos, "Erdos-Renyi")

grpsO = [len(i) for i in lO]
grpsB = [len(i) for i in lB]
grpsE = [len(i) for i in lE]

plt.subplot(3, 1, 1)
plt.hist(grpsO, density=True, bins=20)
plt.title("Sieć oryginalna")

plt.subplot(3, 1, 2)
plt.hist(grpsB, density=True, bins=20)
plt.title("Barabasi-Albert")

plt.subplot(3, 1, 3)
plt.hist(grpsE, density=True, bins=20)
plt.title("Erdos-Renyi")
plt.show()