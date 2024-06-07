from classes.GeometryClasses import Node, Segment, Junction, Tree, TissueHandler
from classes.ConfigClass import Config, Logger
from classes.MatrixHandlerClasses import MatrixHandler, MatrixSolver
from classes.GetFEMClasses import GetFEMHandler1D, GetFEMHandler3D
import numpy as np
import getfem as gf
import sys
import os
import math
import pyvista as pv

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from collections import defaultdict


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, u):
        if self.parent[u] != u:
            self.parent[u] = self.find(self.parent[u])
        return self.parent[u]

    def union(self, u, v):
        root_u = self.find(u)
        root_v = self.find(v)
        
        if root_u != root_v:
            if self.rank[root_u] > self.rank[root_v]:
                self.parent[root_v] = root_u
            elif self.rank[root_u] < self.rank[root_v]:
                self.parent[root_u] = root_v
            else:
                self.parent[root_v] = root_u
                self.rank[root_u] += 1

def dfs(u, parent, time, graph, discovery_time, low, visited, bridges):
    visited[u] = True
    discovery_time[u] = low[u] = time
    time += 1

    for v, edge_id in graph[u]:
        if not visited[v]:
            time = dfs(v, u, time, graph, discovery_time, low, visited, bridges)
            low[u] = min(low[u], low[v])
            
            if low[v] > discovery_time[u]:
                bridges.append((u, v, edge_id))
        elif v != parent:
            low[u] = min(low[u], discovery_time[v])
    
    return time

def find_bridges(n, edges):
    graph = defaultdict(list)
    for u, v, edge_id in edges:
        graph[u].append((v, edge_id))
        graph[v].append((u, edge_id))

    discovery_time = [-1] * n
    low = [-1] * n
    visited = [False] * n
    bridges = []

    time = 0
    for i in range(n):
        if not visited[i]:
            time = dfs(i, -1, time, graph, discovery_time, low, visited, bridges)
    
    return bridges

def is_critical_connection(n, edges, inlets, outlets):
    bridges = find_bridges(n, edges)
    critical_edges = set((u, v, edge_id) for u, v, edge_id in bridges)
    
    edge_id_map = {edge_id: False for u, v, edge_id in edges}

    uf = UnionFind(n)
    for u, v, edge_id in edges:
        if (u, v, edge_id) not in critical_edges and (v, u, edge_id) not in critical_edges:
            uf.union(u, v)

    for edge in critical_edges:
        u, v, edge_id = edge

        # Temporarily remove the edge
        uf_temp = UnionFind(n)
        for u_, v_, edge_id_ in edges:
            if (u, v, edge_id) == (u_, v_, edge_id_) or (v, u, edge_id) == (v_, u_, edge_id_):
                continue
            uf_temp.union(u_, v_)

        is_critical = False
        for inlet in inlets:
            for outlet in outlets:
                if uf_temp.find(inlet) != uf_temp.find(outlet):
                    is_critical = True
                    break
            if is_critical:
                break

        edge_id_map[edge_id] = is_critical
    
    return edge_id_map

# Example usage
n = 10  # Number of points
edges = [
    (0, 1, 0), (2, 1, 1), (2, 0, 2), (1, 3, 3), 
    (3, 4, 4), (3, 6, 5), (4, 7, 6), (6, 8, 7), 
    (7, 9, 8), (6, 2, 9)
]  # Connectivity with edge IDs
inlets = [0]  # Inlet points
outlets = [8]  # Outlet points

critical_connections = is_critical_connection(n, edges, inlets, outlets)
print("Critical Connections:", critical_connections)