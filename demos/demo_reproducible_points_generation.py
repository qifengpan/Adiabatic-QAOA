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

from qiskit_aer import Aer,AerSimulator
from qiskit.providers.basic_provider import BasicSimulator
from qiskit import transpile
from qiskit.circuit.library import EfficientSU2
from qiskit import QuantumCircuit
from qiskit_optimization.converters import QuadraticProgramToQubo


def datapoint_set_generator(points_generator, data_point_size=10, sample_size=100, disconnection_prob=0.0, seeds=None):
    '''generating multiple samplss of data points by varing parts of the data point set paramters'''
    points_set = []
    for i in range(sample_size):
        points_set.append(DataPoint(points_generator(n_points=data_point_size,seed=seeds[i]),disconnection_prob))
    return points_set
    
def random_generataor_with_fixed_clustering_distance(n_points,seed=None):
    '''generating a sample of random generator two clusters points '''
    rng = np.random.default_rng(seed)
    scale = (rng.random(),rng.random())#define packness of each cluster using a random number
    return random_two_clusters_points(cluster_distance_scale=2, scale=scale, n_points=n_points,seed=seed)
    
if __name__ == "__main__":

    file_name = './seeds_blobs_pointsize_18.txt'
    num_points=18
    sample_size=10
    #generate_and_save_seeds(num_seeds=100,filename=file_name) # skip it if you already have the seeds
    seeds = load_seeds(file_name, num_seeds=sample_size)
    points_sets_samples = datapoint_set_generator(random_generataor_with_fixed_clustering_distance, data_point_size=num_points, sample_size=sample_size,seeds=seeds)

    backend = AerSimulator(device='CPU')
    scheduler = QAOAScheduler(LinearScheduler(del_beta=0.4,del_gamma=0.4))
    #scheduler = QAOAScheduler(ExponentialScheduler(del_beta=0.4,del_gamma=0.4,k=2))
    sol = np.zeros(sample_size)
    for i in range(sample_size):
        sol[i],_ = points_sets_samples[i].get_hamiltonian()
    print(sol)



