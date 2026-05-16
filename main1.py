'''
    mohammad mahdi manafi
    CSPE course
    masoud sabaei
    
'''
import numpy as np
import pydtmc
import pylab as p
import scipy as sp
import networkx as nx
import matplotlib.pyplot as plt
import random

def src_dest_generator():
    src_dest = []
    for i in range (0,40):
        a = random.randint(0,6)
        b = random.randint(0,6)
        while (a == b):
            a = random.randint(0,6)
            b = random.randint(0,6)
            
        src_dest.append({"src": a, "dst": b})
        
    return src_dest

def graph_generator(nodes, edges):
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(edges, weight='weight')

    return G
    
def dijkstra_shortest_paths(G, src_dst):
    paths = []
    for i in src_dst:
        paths.append(nx.dijkstra_path(G, source=i['src'], target=i['dst'], weight='weight'))

    return paths

def number_of_cars(G, paths):
    nodes = list(G.nodes)
    edges = list(G.edges)

    prob_matrix = np.zeros(shape=(len(nodes), len(nodes)))
    for path in paths:
        for k in range(len(path) - 1):
            prob_matrix[path[k]][path[k + 1]] += 1

    i = 0
    for row in prob_matrix:
        row_summation = np.sum(row)
        if row_summation != 0:
            for j in range(len(row)):
                prob_matrix[i][j] /= row_summation
        i += 1

    return prob_matrix


def node2edge_path_convertor(paths):
    
    paths_edge_based = []
    for path in paths:
        path_edge = [(path[i], path[i + 1]) for i in range(0, len(path) - 1, 1)]
        paths_edge_based.append(path_edge)

    return paths_edge_based


def number_of_cars_dual(G, paths):
    nodes = list(G.nodes)
    edges = list(G.edges)

    paths_edge_based = node2edge_path_convertor(paths)
    prob_matrix_dual = np.zeros(shape=(len(edges), len(edges)))

    for i, src_edge in enumerate(edges):
        for j, dst_edge in enumerate(edges):
            for path in paths_edge_based:
                if src_edge in path:
                    if dst_edge in path:
                        if (path.index(src_edge) + 1 == path.index(dst_edge)):
                            prob_matrix_dual[i][j] += 1

    all_zero_row = np.where(~prob_matrix_dual.any(axis=1))[0]
    for i in range(len(all_zero_row)):
        prob_matrix_dual[all_zero_row[i]][0] = 1

    i = 0
    for t in prob_matrix_dual:
        row_sum = np.sum(t)
        if row_sum != 0:
            for j in range(len(t)):
                prob_matrix_dual[i][j] /= row_sum

        i += 1
    return prob_matrix_dual


def normalized_travel_time(lengths, speed):
    travel_time = []
    for length in lengths:
        travel_time.append(length / speed)

    for t in range(len(travel_time)):
        travel_time[t] /= min(travel_time)
        
    return travel_time


def matrix_modification(ncd, travel_time):
    n = len(travel_time)
    matrix_modification = np.zeros(shape=(n, n))
    for i in range(n):
        matrix_modification[i][i] = ((travel_time[i] - 1) / travel_time[i])

    for i in range(n):
        for j in range(n):
            if i != j:
                matrix_modification[i][j] = (1 - matrix_modification[i][i]) * ncd[i][j]

    return matrix_modification


def near(a, b):
    return np.abs(a - b) < (1e-8 + 1e-5 * np.abs(b))


def steady_state_prob(p):
    values, vectors = sp.linalg.eig(p, left=True, right=False)
    vectors = vectors.T
    vector = vectors[near(values, 1)]

    steady_state = []
    if len(vector) == 0:
        print('[*]steady state does not exists')
        exit(0)
    else:
        state = (vector / np.sum(vector))[0]
        for i, s in enumerate(state):
            steady_state.append(np.round(state[i].real, 6))

    return steady_state


def density(num_cars, stedy_state, road_len, num_lines):
    density = []
    n = len(stedy_state)
    for i in range(n):
        density.append((num_cars * stedy_state[i]) / (num_lines * road_len[i]))

    return density


def each_edge_cost(length, density):
    cost = []
    normalized_density = []
    max_density = max(density)
    max_len = max(length)
    for i in range(len(density)):
        normalized_density.append((density[i] / max_density) * max_len)

    for i in range(len(density)):
        cost.append(length[i] + 100 * density[i])

    max_cost = max(cost)
    return cost


def edge_cost(edge_costs, edge):
    ret = None
    for e, c in edge_costs:
        if e == edge:
            ret = c
            break

    return ret


def path_cost(edges, costs, paths):
    edge_costs = list(zip(edges, costs))
    costs = []

    paths_edge_based = node2edge_path_convertor(paths)

    for path in paths_edge_based:
        cost = 0
        for edge in path:
            cost += edge_cost(edge_costs, edge)

        costs.append(cost)
        
    return costs


def main(G, src_dst, road_len, speed, num_lines, num_cars):
    paths = dijkstra_shortest_paths(G, src_dst)
    ncd = number_of_cars_dual(G, paths)

    travel_time = normalized_travel_time(road_len, speed)
    matrix_modificat = matrix_modification(ncd, travel_time)
    steady_state = steady_state_prob(matrix_modificat)
    dens = density(num_cars, steady_state, road_len, num_lines)
    edge_cost = each_edge_cost(road_len, dens)
    path_costs = path_cost(G.edges, edge_cost, paths)
    
    colors = range(len(path_costs))
    plt.scatter(range(len(path_costs)), path_costs, c=colors, cmap='viridis')
    plt.xlabel('paths (for each vehicle)')
    plt.ylabel('cost')
    plt.show()

    avg_paths_cost = sum(path_costs) / len(path_costs)
    print(f'average cost of shortest path: {avg_paths_cost}')

    return edge_cost


if __name__ == '__main__':
    nodes = [0, 1, 2, 3, 4, 5, 6]
    edges = [(0, 1, 5),(1, 2, 10),(2, 3, 15),(2, 1, 12),(3, 4, 20),(3, 0, 9),(3, 6, 14),(4, 5, 25),(4, 3, 6),(4, 1, 15),(5, 4, 3),(6, 3, 10),(6, 5, 8)]
    speed = 40
    num_lines = 1
    src_dst = [{'src': 0, 'dst': 1},
               {'src': 0, 'dst': 2},
               {'src': 0, 'dst': 2},
               {'src': 0, 'dst': 3},
               {'src': 0, 'dst': 3},
               {'src': 0, 'dst': 3},
               {'src': 0, 'dst': 3},
               {'src': 0, 'dst': 4},
               {'src': 0, 'dst': 5},
               {'src': 0, 'dst': 6},
               {'src': 1, 'dst': 0},
               {'src': 1, 'dst': 0},
               {'src': 1, 'dst': 2},
               {'src': 1, 'dst': 3},
               {'src': 1, 'dst': 4},
               {'src': 1, 'dst': 5},
               {'src': 2, 'dst': 0},
               {'src': 2, 'dst': 0},
               {'src': 2, 'dst': 1},
               {'src': 2, 'dst': 3},
               {'src': 2, 'dst': 4},
               {'src': 2, 'dst': 5},
               {'src': 3, 'dst': 0},
               {'src': 3, 'dst': 1},
               {'src': 3, 'dst': 4},
               {'src': 3, 'dst': 5},
               {'src': 3, 'dst': 5},
               {'src': 4, 'dst': 0},
               {'src': 4, 'dst': 0},
               {'src': 4, 'dst': 0},
               {'src': 4, 'dst': 0},
               {'src': 4, 'dst': 1},
               {'src': 4, 'dst': 2},
               {'src': 4, 'dst': 3},
               {'src': 4, 'dst': 5},
               {'src': 5, 'dst': 0},
               {'src': 5, 'dst': 1},
               {'src': 5, 'dst': 1},
               {'src': 5, 'dst': 2},
               {'src': 5, 'dst': 2},
               {'src': 5, 'dst': 3},
               {'src': 5, 'dst': 3},
               {'src': 5, 'dst': 3},
               {'src': 5, 'dst': 6},
               {'src': 5, 'dst': 6},
               {'src': 5, 'dst': 4},
               {'src': 6, 'dst': 0},
               {'src': 6, 'dst': 1},
               {'src': 6, 'dst': 2}
               ]
    #src_dst = src_dest_generator()
    num_cars = len(src_dst)
    road_len = []
    for r in edges:
        road_len.append(r[2])

    G = graph_generator(nodes, edges)

    roads = list(zip(G.edges, road_len))
    edge_costs = main(G, src_dst, road_len, speed, num_lines, num_cars)

    while True:
        avg_costs = sum(edge_costs) / len(edge_costs)
        updated_G = G.copy()
        i = 0
        for s, d, w in updated_G.edges(data=True):
            w['weight'] = edge_costs[i]
            i += 1

        edge_costs = main(updated_G, src_dst, road_len, speed, num_lines, num_cars)
        new_avg_costs = sum(edge_costs) / len(edge_costs)
        print(f'avg: {avg_costs}')
        print(f'new: {new_avg_costs}')
        if np.isclose(avg_costs, new_avg_costs):
            break
