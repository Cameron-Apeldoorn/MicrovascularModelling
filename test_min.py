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


class Graph:
    def __init__(self):
        self.adjacency_list = {}
        self.edge_list = {}

    def add_undirected_edge(self, u: int, v: int, edge_id: int):
        """
        Function to add an undirected edge to the graph.
        :param u: A graph vertex ID associated with the starting point of the edge.
        :param v: A graph vertex ID associated with the ending point of the edge.
        :param edge_id: A graph edge ID associated with the pair of vertex IDs u and v.
        """
        if u not in self.adjacency_list:
            self.adjacency_list[u] = []
            self.edge_list[u] = {}

        if v not in self.adjacency_list:
            self.adjacency_list[v] = []
            self.edge_list[v] = {}

        self.adjacency_list[u].append(v)
        self.adjacency_list[v].append(u)
        self.edge_list[u][v] = edge_id
        self.edge_list[v][u] = edge_id

    def find_segments(self):
        visited_edges = set()
        segments = []

        def traverse_segment(start_vertex):
            current_vertex = start_vertex
            segment_edges = []
            
            while current_vertex is not None:
                next_vertex = None
                for neighbor in self.adjacency_list[current_vertex]:
                    edge_id = self.edge_list[current_vertex][neighbor]
                    if (current_vertex, neighbor) not in visited_edges and (neighbor, current_vertex) not in visited_edges:
                        visited_edges.add((current_vertex, neighbor))
                        visited_edges.add((neighbor, current_vertex))
                        segment_edges.append(edge_id)
                        if len(self.adjacency_list[neighbor]) == 2:
                            next_vertex = neighbor
                            break
                        else:
                            next_vertex = None
                            break
                current_vertex = next_vertex
            
            return segment_edges

        for vertex in self.adjacency_list:
            if len(self.adjacency_list[vertex]) != 2:
                for neighbor in self.adjacency_list[vertex]:
                    edge_id = self.edge_list[vertex][neighbor]
                    if (vertex, neighbor) not in visited_edges and (neighbor, vertex) not in visited_edges:
                        visited_edges.add((vertex, neighbor))
                        visited_edges.add((neighbor, vertex))
                        segment_edges = [edge_id]
                        if len(self.adjacency_list[neighbor]) == 2:
                            segment_edges.extend(traverse_segment(neighbor))
                        segments.append(segment_edges)

        return segments

# Example usage
graph = Graph()
graph.add_undirected_edge(1, 2, 101)
graph.add_undirected_edge(2, 3, 102)
graph.add_undirected_edge(3, 4, 103)
graph.add_undirected_edge(4, 5, 104)
graph.add_undirected_edge(5, 6, 105)
graph.add_undirected_edge(6, 7, 106)
graph.add_undirected_edge(7, 8, 107)
graph.add_undirected_edge(2, 9, 108)
graph.add_undirected_edge(3, 10, 109)
graph.add_undirected_edge(5, 11, 110)

segments = graph.find_segments()
print("Segments:", segments)
