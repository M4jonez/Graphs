import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms.link_prediction import jaccard_coefficient

folder_path = "WRUT Okna"


#tworzenie grafu
def load_graph(file_path):
    G = nx.Graph()
    with open(file_path, 'r') as f:
        for line in f:
            u, v, weight = line.strip().split(';')
            weight = float(weight.replace(',', '.'))
            G.add_edge(u, v, weight=float(weight))
    return G


#przewidywanie
#Common neighbors — im więcej wspólnych sąsiadów tym większe prawdopodobieństwo krawędzi
#Jaccard coefficient — common neighbors/liczba wszystkich unikalnych sąsiadów obu wierzchołków
def predict(G, method):
    preds = []
    if method == "common_neighbors":
        for u, v in nx.non_edges(G):
            score = len(list(nx.common_neighbors(G, u, v)))
            if score > 0:
                preds.append(((u, v), score))
    elif method == "jaccard_coefficient":
        preds = [((u, v), p) for u, v, p in jaccard_coefficient(G)]
    preds.sort(key=lambda x: -x[1])
    return [pair for pair, _ in preds]


#ocena predykcji
def evaluate_predictions(predicted, actual_graph, top_k):
    correct = 0
    for (u, v) in predicted[:top_k]:
        if actual_graph.has_edge(u, v):
            correct += 1
    return correct/top_k


#kolorowanie krawędzi
def visualize_predictions(G1, G2, predicted, top_k):
    pos = nx.spring_layout(G2)

    existing_edges = set(G1.edges())
    actual_edges = set(G2.edges())
    predicted_edges = set(predicted[:top_k])
    correct_predictions = []
    for i in predicted_edges:
        if i in actual_edges:
            correct_predictions.append(i)

    plt.figure(figsize=(10, 8))
    existing_edges = [(u, v) for u, v in existing_edges if u in G2 and v in G2]
    predicted_edges = [(u, v) for u, v in predicted_edges if u in G2 and v in G2]
    correct_predictions = [(u, v) for u, v in correct_predictions if u in G2 and v in G2]
    nx.draw_networkx_edges(G2, pos, edgelist=existing_edges, edge_color='black', alpha=0.2)
    nx.draw_networkx_edges(G2, pos, edgelist=list(predicted_edges), edge_color='red', width=1, label='Incorrect predictions')
    nx.draw_networkx_edges(G2, pos, edgelist=list(correct_predictions), edge_color='green', width=2, label='Correct predictions')
    plt.title("Wizualizacja połączeń")
    plt.axis('off')
    plt.legend(loc='lower left')
    plt.show()



ev3C = []
ev3J = []

#OKNO = 3
for i in range(1,201):
    p = str(i)
    k = str(i+1)
    while len(p)<5:
        p = "0"+p
    while len(k)<5:
        k = "0"+k
    g1_path = os.path.join(folder_path, f"o3p3_{p}.txt")
    g2_path = os.path.join(folder_path, f"o3p3_{k}.txt")
    G1 = load_graph(g1_path)
    G2 = load_graph(g2_path)
    predC = predict(G1, "common_neighbors")
    predJ = predict(G1, "jaccard_coefficient")
    visualize_predictions(G1, G2, predJ, top_k=100)
    visualize_predictions(G1, G2, predC, top_k=100)
    ev3C.append(evaluate_predictions(predC, G2, 100)) #sprawdzamy dla top 100 predykcji o największym score
    ev3J.append(evaluate_predictions(predJ, G2, 100))
    print("3 ", i)


avg_pred_3C = sum(ev3C)/len(ev3C)
avg_pred_3J = sum(ev3J)/len(ev3J)
print("Średnia jakość predykcji z okna czasowego 3 za pomocą:")
print("\tCommon neighbors: ",avg_pred_3C)
print("\tJaccard coefficient: ",avg_pred_3J)



ev7C = []
ev7J = []
#OKNO = 7
for i in range(1,86):
    p = str(i)
    k = str(i+1)
    while len(p)<5:
        p = "0"+p
    while len(k)<5:
        k = "0"+k
    g1_path = os.path.join(folder_path, f"o7p7_{p}.txt")
    g2_path = os.path.join(folder_path, f"o7p7_{k}.txt")
    G1 = load_graph(g1_path)
    G2 = load_graph(g2_path)
    predC = predict(G1, "common_neighbors")
    predJ = predict(G1, "jaccard_coefficient")
    visualize_predictions(G1, G2, predJ, top_k=100)
    visualize_predictions(G1, G2, predC, top_k=100)
    ev7C.append(evaluate_predictions(predC, G2, 100))  # sprawdzamy dla top 100 predykcji
    ev7J.append(evaluate_predictions(predJ, G2, 100))
    print("7 ",i)


avg_pred_7C = sum(ev7C)/len(ev7C)
avg_pred_7J = sum(ev7J)/len(ev7J)
print("Średnia jakość predykcji z okna czasowego 7 za pomocą:")
print("\tCommon neighbors: ",avg_pred_7C)
print("\tJaccard coefficient: ",avg_pred_7J)



#TRENDY
t3 = []
for i in range(1,201):
    p = str(i)
    while len(p)<5:
        p = "0"+p
    g_path = os.path.join(folder_path, f"o3p3_{p}.txt")
    G = load_graph(g_path)
    t3.append(G.number_of_edges())

t7 = []
for i in range(1,86):
    p = str(i)
    while len(p)<5:
        p = "0"+p
    g_path = os.path.join(folder_path, f"o7p7_{p}.txt")
    G = load_graph(g_path)
    t7.append(G.number_of_edges())

x = [i for i in range (1,201)]
plt.subplot(2, 1, 1)
plt.plot(x,t3)
plt.xticks(np.arange(min(x)-1, max(x)+1, 10))
plt.title("Okno 3")

x = [i for i in range (1,86)]
plt.subplot(2, 1, 2)
plt.plot(x,t7)
plt.xticks(np.arange(min(x)-1, max(x)+1, 10))
plt.title("Okno 7")
plt.show()