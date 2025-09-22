from scipy.io import mmread
import igraph as ig
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

matrix = mmread("web-edu.mtx")
edges = list(zip(matrix.row, matrix.col)) #Konwersja do listy krawędzi
g = ig.Graph(edges) #Utworzenie grafu nieskierowanego

fig, ax = plt.subplots()
ig.plot(g, target=ax, vertex_size=10, vertex_color='blue', edge_color='grey')
plt.show()

print("Prosty: ", g.is_simple()) #brak pętli własnych i krawędzi wielokrotnych
print("Skierowany: ", g.is_directed())
print("Ważony: ", "weight" in g.edge_attributes())
print("Spójny: ", g.is_connected(), "\n")

print("Rząd (liczba wierzchołków): ", g.vcount())
print("Rozmiar (liczba krawędzi): ", g.ecount(), "\n")

print("Stopień wierzchołków: ", g.degree())
print("Bliskość wierzchołków: ", g.closeness())
print("Pośrednictwo wierzchołków: ", g.betweenness(), "\n")

print("Pośrednictwo krawędzi: ", g.edge_betweenness(), "\n")

print("Najważniejszy wierzchołek wg. stopnia wierzchołków: ", np.argmax(g.degree())) #liczba krawędzi wychodzących od wierzchołka
print("Najważniejszy wierzchołek wg. bliskości wierzchołków: ", np.argmax(g.closeness())) #odwrotność średniej odległości do innych wierzchołków
print("Najważniejszy wierzchołek wg. pośrednictwa wierzchołków: ", np.argmax(g.betweenness()), "\n") #ile stracimy jak usuniemy wierzchołek
print("Najważniejsza krawędź wg. pośrednictwa krawędzi: ", np.argmax(g.edge_betweenness()), "\n") #jak często krawędź występuje w najkrótszych ścieżkach

#utworzenie podgrafu
wierzchołki = [i for i in range(100)]
nv = g.subgraph(wierzchołki)
nv.simplify(multiple=True)

#Macierz sąsiedztwa
adj_matrix = np.array(nv.get_adjacency())

plt.figure(figsize=(6, 6))
sns.heatmap(adj_matrix, cmap='Blues', cbar=False, linewidths=0.5)
plt.xlabel("Wierzchołki")
plt.ylabel("Wierzchołki")
plt.title("Macierz Sąsiedztwa")
plt.show()

#Macierz incydencji
incidence_matrix = np.zeros((nv.vcount(),nv.ecount()))
for edge, (v1, v2) in enumerate(nv.get_edgelist()):
    incidence_matrix[v1, edge] = 1
    incidence_matrix[v2, edge] = 1

plt.figure(figsize=(8, 6))
sns.heatmap(incidence_matrix, cmap='Blues', cbar=False, linewidths=0.5)
plt.xlabel("Krawędzie")
plt.ylabel("Wierzchołki")
plt.title("Macierz Incydencji")
plt.show()