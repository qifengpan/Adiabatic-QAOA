import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qaoa_circuit import *
from data_points import * 
from data_generator import *
from scheduler import *
from gauge_potential import *

import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit.providers.basic_provider import BasicSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt
from itertools import product

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for _ in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size),disconnection_prob))
    return points_set

def evaluate_results_of_lr_qaoa(backend, scheduler, points_samples, n_qubits, n_layers):
    '''
    evaluate the probability and mean value of applying lr-qaoa to all point
    '''
    results = []
    for sample_i in points_samples:
        results.append(sample_i.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_qubits, n_layers, scheduler))
    return results



def binary_solution_to_string(binary_list):
    """Convert a binary list to a string representation."""
    return "".join(map(str, binary_list))

def cost_function(binary_solution,Qubo):
    """Define the cost function for a given binary solution."""
    # Example: Sum of all bits (modify this based on your problem)
    return cost_maxcut(binary_solution, Qubo)

def evaluate_all_solutions(n, Qubo):
    """Generate all possible solutions, compute their costs, and plot the results."""
    solutions = [np.array(seq, dtype=int) for seq in product([0, 1], repeat=n)]
    costs = [cost_function(sol, Qubo) for sol in solutions]

    # Convert binary solutions to indices for plotting
    x_labels = [int("".join(map(str, sol)), 2) for sol in solutions]  # Convert binary to integer index

    # Plot the cost distribution
    plt.figure(figsize=(12, 6))
    plt.scatter(x_labels, costs, c=costs, cmap="viridis", edgecolors="k", s=100)
    plt.xlabel("Binary Solution (as integer index)")
    plt.ylabel("Cost")
    plt.title(f"Cost Distribution for {n}-bit Binary Solutions")
    plt.colorbar(label="Cost Value")
    plt.grid(alpha=0.3)

    # Annotate points with binary solutions
#    for x, sol in zip(x_labels, solutions):
#        plt.text(x, cost_function(sol) + 0.2, sol, fontsize=9, ha="center")

    plt.show()

def visualize_qaoa_results(results_dict, Qubo):
    """
    Visualizes QAOA results.
    
    Parameters:
        results_dict (dict): {solution (bitstring): count}
        cost_function (func): Function to compute cost from a bitstring
    """
    bitstrings = list(results_dict.keys())
    counts = np.array(list(results_dict.values()))

    # Convert bitstrings to integers
    x_values = np.array([int(b, 2) for b in bitstrings])
    
    for i in range(len(bitstrings)):
        bitstrings[i]=np.array([int(char)*1.0 for char in bitstrings[i]])
    
    # Compute costs
    y_values = np.array([cost_function(b,Qubo) for b in bitstrings])

    # Normalize count for better visualization
    sizes = 1000 * (counts / max(counts))  # Scale sizes

    # Scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(x_values, y_values, s=sizes, alpha=0.6, edgecolors="black")
    plt.xlabel("Solution (as integer)")
    plt.ylabel("Cost")
    plt.title("QAOA Solution Distribution")
    plt.grid(True)
    
    # Show plot
    plt.show()
    
if __name__ == "__main__":

    backend = AerSimulator(device='CPU')
    scheduler = QAOAScheduler(ExponentialScheduler(k=3))
    qubit_size = 18
    sample_size= 100
    points_sets_samples = datapoint_set_generator(blobs_points, data_point_size=qubit_size, sample_size=sample_size)
    results = evaluate_results_of_lr_qaoa(backend, scheduler, points_sets_samples, qubit_size, qubit_size*2)

    y_feature=[]
    y_feature.append([i_result["probability"] for i_result in results])

    
    filtered_samples_high_prob  = [points_sets_samples[i] for i in range(sample_size) if y_feature[0][i]>0.65]
    filtered_samples_low_prob  = [points_sets_samples[i] for i in range(sample_size) if y_feature[0][i]<0.45]

     
    evaluate_all_solutions(qubit_size,filtered_samples_high_prob[0].qubo_matrix)
    print(filtered_samples_high_prob[0].calculate_laplacian_gap())
    evaluate_all_solutions(qubit_size,filtered_samples_low_prob[0].qubo_matrix)
    print(filtered_samples_low_prob[0].calculate_laplacian_gap())

    _,filtered_samples_high_prob_h = filtered_samples_high_prob[0].get_hamiltonian()
    _,filtered_samples_low_prob_h  = filtered_samples_low_prob[0].get_hamiltonian()
    statevectors_high_prob, final_circuit = qaoa_circ_with_tracking(filtered_samples_high_prob_h, scheduler, n_layers=qubit_size*2, n_qubits=qubit_size)
    statevectors_low_prob, final_circuit = qaoa_circ_with_tracking(filtered_samples_low_prob_h, scheduler, n_layers=qubit_size*2, n_qubits=qubit_size)
    
    visualize_qaoa_results(statevectors_high_prob['Layer 1'],filtered_samples_high_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_high_prob['Layer 10'],filtered_samples_high_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_high_prob['Layer 20'],filtered_samples_high_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_high_prob['Layer 26'],filtered_samples_high_prob[0].qubo_matrix)

    samples, depth= qaoa_circ(backend, filtered_samples_high_prob_h, scheduler, 36, 18, 1024)

    visualize_qaoa_results(samples,filtered_samples_high_prob[0].qubo_matrix)

    visualize_qaoa_results(statevectors_low_prob['Layer 1'],filtered_samples_low_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_low_prob['Layer 10'],filtered_samples_low_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_low_prob['Layer 20'],filtered_samples_low_prob[0].qubo_matrix)
    visualize_qaoa_results(statevectors_low_prob['Layer 26'],filtered_samples_low_prob[0].qubo_matrix)
    samples, depth= qaoa_circ(backend, filtered_samples_low_prob_h, scheduler, 36, 18, 1024)

    visualize_qaoa_results(samples,filtered_samples_low_prob[0].qubo_matrix)
 
