from scipy.io import mmread
import igraph as ig
import numpy as np
import matplotlib.pyplot as plt

matrix = mmread("web-edu.mtx")
edges = list(zip(matrix.row, matrix.col)) #Konwersja do listy krawędzi
g = ig.Graph(edges) #Utworzenie grafu

#Rozkład stopni wierzchołków (w skali logarytmicznej) nie bezskalowy
degrees = g.degree()
hist, bins = np.histogram(degrees, bins=np.logspace(np.log10(1), np.log10(max(degrees) + 1), 20), density=True)
bin_centers = (bins[:-1] + bins[1:]) / 2
plt.figure(figsize=(8, 6))
plt.scatter(bin_centers, hist)
plt.xscale("log")
plt.yscale("log")
plt.title("Rozkład stopni wierzchołków")
plt.xlabel("Stopień")
plt.ylabel("Liczba wierzchołków")
plt.show()

#Gęstość sieci (stosunek liczby krawędzi do możliwej liczby krawędzi)
density = g.density()
print("Gęstość sieci: ", density)

#Średnica sieci (odległość 2 najodleglejszych wierzchołków grafu)
if g.is_connected():
    diameter = g.diameter()
    print("Średnica sieci: ", diameter)
else:
    print("Graf nie jest spójny.")

#Średnia długość ścieżki
if g.is_connected():
    avg_path_length = g.average_path_length()
    print("Średnia długość ścieżki: ", avg_path_length)

#Najkrótsza ścieżka między dwoma wskazanymi wierzchołkami
source, target = 0, 10 #wybrane wierzchołki
if g.is_connected():
    shortest_path = g.get_shortest_paths(source, to=target)
    print(f"Najkrótsza ścieżka między {source} a {target}: ", shortest_path)

#Rozkład długości ścieżek
if g.is_connected():
    path_lengths = []
    for v in range(g.vcount()):
        path_lengths.extend(g.distances(v)[0])
    plt.hist(path_lengths, bins=(max(path_lengths)+1), density=True)
    plt.title("Rozkład długości ścieżek")
    plt.xlabel("Długość ścieżki")
    plt.ylabel("Liczba par wierzchołków")
    plt.show()

#Rozkład miar centralności wierzchołków
degree = g.degree() #liczba krawędzi wychodzących od wierzchołka
betweenness = g.betweenness() #odwrotność średniej odległości do innych wierzchołków
closeness = g.closeness() #ile stracimy jak usuniemy wierzchołek
edge = g.edge_betweenness() #jak często krawędź występuje w najkrótszych ścieżkach

plt.subplot(2, 2, 1)
plt.hist(degree, bins=30, density=True)
plt.title("degree")
plt.subplot(2, 2, 2)
plt.hist(betweenness, bins=30, density=True)
plt.title("betweenness")
plt.subplot(2, 2, 3)
plt.hist(closeness, bins=30, density=True)
plt.title("closeness")
plt.subplot(2, 2, 4)
plt.hist(edge, bins=30, density=True)
plt.title("edge betweenness")
plt.show()

#PageRank (wpływ wierzchołka)
pagerank = g.pagerank()
print("PageRank: ", pagerank)
plt.hist(pagerank, bins=20)
plt.title("PageRank wierzchołków")
plt.show()

#Składowe spójne
components = g.connected_components()
print("Liczba składowych spójnych: ", len(components))

#K-spójność (podgraf po usunięciu wierzchołków o stopniu mniejszym od k)
k_core = g.k_core(3)
print("Liczba wierzchołków przy k=3: ", k_core.vcount())

#Kategorie węzłów
hubs = g.hub_score() #point to
bridges = g.bridges() #are pointed to
authorities = g.authority_score()
clusters = g.transitivity_local_undirected()

clusters = [i for i, c in enumerate(clusters) if c > 0.5]  # Próg klastrowania
hubs = [i for i, score in enumerate(hubs) if score > 0.5]  # Próg dla hubów
authorities = [i for i, score in enumerate(authorities) if score > 0.5]  # Próg dla autorytetów
normal = list(set(range(g.vcount())) - set(hubs) - set(bridges) - set(authorities) - set(clusters))

color_map = {node: "gray" for node in normal}
color_map.update({node: "yellow" for node in clusters})
color_map.update({node: "red" for node in hubs})
color_map.update({node: "blue" for node in bridges})
vertex_colors = [color_map[v.index] for v in g.vs]

# orders = [1 for _ in range(g.vcount())]
# for i in range(len(orders)):
#     if i in hubs or i in authorities or i in bridges:
#         orders[i] = 3
#     elif i in clusters:
#         orders[i] = 2
# orderDict = [orders[v.index] for v in g.vs]

fig, ax = plt.subplots(figsize=(6,6))
ig.plot(g, target=ax, vertex_size=20, vertex_color=vertex_colors, vertex_frame_color='black', edge_color='gray')
plt.show()

print("Hubs: ", hubs)
print("Authorities: ", authorities)
print("Bridges: ", bridges)
print("Clusters: ", clusters)

#Kliki
print("Największe kliki: ", g.largest_cliques())

cliques = g.cliques(min=3, max=10)  # Kliki od 3 wierzchołków do 10
clique_sizes = [len(c) for c in cliques]
size_counts = {size: clique_sizes.count(size) for size in set(clique_sizes)}

plt.bar(size_counts.keys(), size_counts.values(), color='blue', alpha=0.7)
plt.xlabel("Rozmiar kliki")
plt.ylabel("Liczba klik")
plt.title("Histogram liczby klik dla rzędu (3, 10) ")
plt.xticks(range(min(size_counts), max(size_counts) + 1))
plt.show()

def find_near_cliques(graph):
    prog = 0.8
    cliques = graph.cliques(min=3, max=4) #szukamy podklik w przedziale klik
    near_cliques = []
    for clique in cliques:
        subgraph = graph.subgraph(clique)  # Tworzymy podgraf dla kliki
        density = subgraph.density()
        if density >= prog:
            near_cliques.append(clique)
    return near_cliques

near_cliques = find_near_cliques(g)

'''print(f"Liczba n-podklik rzędu (3, 10): ", len(near_cliques))
for i, clique in enumerate(near_cliques):
    print(f"N-podklika {i + 1}: {clique}")'''