import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from qaoa_circuit import *
from data_points import *
from data_generator import *
from scheduler import *

import time
import numpy as np
#import cupy as cp  # GPU-backed NumPy alternative
from qiskit_aer import Aer,AerSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo

import matplotlib.pyplot as plt
import pickle

def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for _ in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size),disconnection_prob))
    return points_set
def random_generataor_with_fixed_clustering_distance(n_points):
    return random_two_clusters_points(cluster_distance_scale=0.3, n_points=n_points)
 
def plot_results_as_contour_points(x,y,prob):
    '''
    plot the given x and y and prob as contour
    '''
    # Create meshgrid (indexing="ij" ensures correct shape)
    X, Y = np.meshgrid(x, y, indexing="ij")  
    
    # Plot contour
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(X, Y, prob, levels=20, cmap='viridis')  # Filled contour plot
    plt.colorbar(contour, label="Probability")
    plt.xlabel("layers-axis")
    plt.ylabel("delta-axis")
    plt.show()

if __name__ == "__main__":
   
    backend = AerSimulator(device='CPU')
    n_points = 18
    test_data_points=DataPoint(random_generataor_with_fixed_clustering_distance(n_points=n_points))
    print(f"selected set has a modified gap value: {test_data_points.calculate_laplacian_gap()}")
    #test_data_points.plot_data()
    delta_samples = np.linspace(0.05,1,20)
    layersize_samples = np.array([1,2,4,8,10])*n_points
    repeat = 5
    exp_results = np.zeros([len(layersize_samples),len(delta_samples)])
    lin_results = np.zeros([len(layersize_samples),len(delta_samples)])
    #print(exp_results.shape)
    for i in range(len(layersize_samples)):
        for j in range(len(delta_samples)):
            exp_prob = 0
            lin_prob = 0
            lin_scheduler_i = QAOAScheduler(LinearScheduler(del_beta=delta_samples[j],del_gamma=delta_samples[j]))
            exp_scheduler_i = QAOAScheduler(ExponentialScheduler(del_beta=delta_samples[j],del_gamma=delta_samples[j],k=3))
            for _ in range(repeat):
                lin_result = test_data_points.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_points, layersize_samples[i],lin_scheduler_i)
                exp_result = test_data_points.use_lr_qaoa_solve_corresponding_max_cut_problem(backend, n_points, layersize_samples[i],exp_scheduler_i)
                exp_prob = exp_prob + exp_result["probability"]
                lin_prob = lin_prob + lin_result["probability"]
            exp_results[i,j] = exp_prob / repeat
            lin_results[i,j] = lin_prob / repeat    
        print(f"samples for layer= {layersize_samples[i]} finished")
    store_result_in_list = []
    #with open("store_contour_data_expo_scheduler_5_20.pkl","wb") as file:
    #    pickle.dump(store_result_in_list,file)
    plot_results_as_contour_points(layersize_samples,delta_samples,exp_results)
    plot_results_as_contour_points(layersize_samples,delta_samples,lin_results)
