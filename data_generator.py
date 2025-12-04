import numpy as np
from sklearn.datasets import make_blobs, make_moons

def generate_and_save_seeds(num_seeds=100, filename="seeds.txt"):
    """
    Generate a list of random seeds and save them to a file.

    :param num_seeds: Number of seeds to generate.
    :param filename: File to save the seeds.
    """
    seeds = np.random.randint(0, 2**32, size=num_seeds)  # Generate random seeds
    np.savetxt(filename, seeds, fmt="%d")  # Save to file as integers
    print(f"Saved {num_seeds} seeds to {filename}")

def load_seeds(filename="seeds.txt", num_seeds=10):
    """
    Load a certain number of seeds from a file.

    :param filename: File containing the seeds.
    :param num_seeds: Number of seeds to load.
    :return: A list of seeds.
    """
    seeds = np.loadtxt(filename, dtype=int)
    return seeds[:num_seeds]  # Get only the required number of seeds


def random_two_clusters_points(cluster_distance_scale=1, scale=(0.1,0.1), n_points=20, seed=None):
    '''
    generate two data clusters followed by Gaussion distribution and merge them into 
    one cluster
    '''
    rng = np.random.default_rng(seed)

    loc = [0, cluster_distance_scale]
    cluster_1 = rng.normal(loc=loc[0], scale=scale[0], size=(n_points // 2, 2))
    cluster_2 = rng.normal(loc=loc[1], scale=scale[1], size=(n_points // 2, 2))
    return np.vstack((cluster_1,cluster_2))

def random_unbalanced_two_clusters_points(cluster_distance_scale=1, scale=0.1, n_points=20, seed=None):
    '''
    generate two data clusters followed by Gaussion distribution and merge them into one cluster
    one of these cluster contains only one single point
    '''
    rng = np.random.default_rng(seed)

    loc = [0, cluster_distance_scale]
    cluster_1 = rng.normal(loc=loc[0], scale=scale, size=(7, 2))
    cluster_2 = rng.normal(loc=loc[1], scale=scale, size=(n_points-7, 2))
    return np.vstack((cluster_1,cluster_2))

def random_single_cluster_points(n_points=20, seed=None):
    '''
    generate two data clusters followed by Gaussion distribution and merge them into 
    one cluster
    '''
    rng = np.random.default_rng(seed)
    cluster = rng.normal(loc=0, scale=0.5, size=n_points)
    return np.vstack(cluster)

def blobs_points(n_points=20, n_components=2, seed=None):
    '''
    generate blobs dataset
    '''
    X, _ = make_blobs(
    n_samples=n_points, centers=n_components, cluster_std=0.60, random_state=seed)
    return X

def moons_points(n_points=20, n_components=2, seed=None):
    """
    generate moons dataset
    """
    X,_= noisy_moons = make_moons(n_samples=n_points, noise=0.1, random_state=seed)
#     X=StandardScaler().fit_transform(X)
    return X


