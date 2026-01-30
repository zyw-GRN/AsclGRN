import networkx as nx
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch.utils.data import Dataset
import scipy.io as sio
import numpy as np
import torch
import os
from torch_geometric.utils import to_networkx, from_scipy_sparse_matrix, k_hop_subgraph
from torch_geometric.datasets import Planetoid
import random
import time
from torch.nn.utils.rnn import pad_sequence
from ogb.linkproppred import PygLinkPropPredDataset
import multiprocessing as mp
from tqdm import tqdm
import pandas as pd
from torch_geometric.loader import DataLoader

def load_data(args, exp_path, file_path):
    """
    Load dataset, construct adjacency matrix, extract node features, and prepare subgraphs
    """
    exp_file = exp_path + '/BL--ExpressionData.csv'
    tf_file = exp_path + '/TF.csv'
    target_file = exp_path + '/Target.csv'

    train_file = file_path + '/Train_set.csv'
    val_file = file_path + '/val_set_file'
    test_file = file_path + '/Test_set.csv'

    data_input = pd.read_csv(exp_file, index_col=0)
    loader = load_data1(data_input)
    feature = loader.exp_data()
    feature = torch.from_numpy(feature)
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    train_data = pd.read_csv(train_file, index_col=0).values
    validation_data = pd.read_csv(val_file, index_col=0).values
    test_data = pd.read_csv(test_file, index_col=0).values
    train_data = np.vstack((train_data, validation_data))

    train_positive = train_data[train_data[:, 2] == 1]
    num_nodes = feature.shape[0]
    adj = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                        shape=(num_nodes, num_nodes), dtype=np.float32)

    adj_o = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    num_nodes = adj_o.shape[0]
    edge_index, _ = from_scipy_sparse_matrix(adj_o)
    # Generate subgraphs
    sub_train_list = []
    for i in tqdm(range(len(train_data))):
        gene1, gene2, label = train_data[i]
        node_pair = [gene1, gene2]
        sub_data = node_pair_hop_subgraph(edge_index, feature, node_pair, 1, label, num_nodes)
        sub_train_list.append(sub_data)
    sub_test_list = []
    for i in tqdm(range(len(test_data))):
        gene1, gene2, label = test_data[i, 0], test_data[i, 1], test_data[i, 2]
        node_pair = [gene1, gene2]
        sub_data = node_pair_hop_subgraph(edge_index, feature, node_pair, 1, label, num_nodes)
        sub_test_list.append(sub_data)


    # Construct edge index for PyG
    edges = adj_o.nonzero()
    edge_index = torch.tensor(np.vstack((edges[0], edges[1])), dtype=torch.long)

    # Build DataLoader
    train_loader = DataLoader(sub_train_list, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(sub_test_list, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    x = feature
    args.dimensions = x.shape[1]
    dataset = Data(x=x, edge_index=edge_index)
    return dataset, train_loader, test_loader


def loss_cl(x1, x2):
    T = 0.5
    batch_size, _ = x1.size()
    x1_abs = x1.norm(dim=1)
    x2_abs = x2.norm(dim=1)

    sim_matrix_a = torch.einsum('ik,jk->ij', x1, x2) / torch.einsum('i,j->ij', x1_abs, x2_abs)
    sim_matrix_a = torch.exp(sim_matrix_a / T)
    pos_sim_a = sim_matrix_a[range(batch_size), range(batch_size)]
    loss_a = pos_sim_a / (sim_matrix_a.sum(dim=1) - pos_sim_a)
    loss_a = - torch.log(loss_a).mean()

    sim_matrix_b = torch.einsum('ik,jk->ij', x2, x1) / torch.einsum('i,j->ij', x2_abs, x1_abs)
    sim_matrix_b = torch.exp(sim_matrix_b / T)
    pos_sim_b = sim_matrix_b[range(batch_size), range(batch_size)]
    loss_b = pos_sim_b / (sim_matrix_b.sum(dim=1) - pos_sim_b)
    loss_b = - torch.log(loss_b).mean()

    loss = (loss_a + loss_b) / 2
    return loss

class SubgraphData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'pair_idx':
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)
def node_pair_hop_subgraph(edge_index, features, node_pair, h, label, num_nodes):

    nodes, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=torch.tensor(node_pair),
        num_hops=h,
        edge_index=edge_index,
        relabel_nodes=True,
        num_nodes=num_nodes
    )

    x = features[nodes]

    data = SubgraphData(
        x=x,
        nodes=nodes,
        edge_index=sub_edge_index,
        y=torch.tensor([label]),
        mapping=mapping,
        node_pair=torch.tensor(node_pair)
    )
    data.pair_idx = mapping.long()

    return data


@torch.no_grad()
def get_embedding_matrix(model, loader, dataset, adj_s):
    """
    Collect embeddings from the model and attach labels for evaluation or saving
    """
    num_sample = len(loader.dataset)
    embedding_matrix = np.zeros((num_sample, 96 * 4 + 1))  # last column for label
    index = 0
    for idx, (label, inp) in enumerate(loader):
        num = len(label)
        _, _, _, features = model(dataset, adj_s, inp)
        embedding_matrix[index: index + num, :-1] = features.detach().cpu().numpy()
        embedding_matrix[index: index + num, -1] = label.numpy().astype(np.int32)
        index += num
    return embedding_matrix

class load_data1():
    def __init__(self, data, normalize=True):
        self.data = data
        self.normalize = normalize

    def data_normalize(self,data):
        standard = StandardScaler()
        epr = standard.fit_transform(data.T)

        return epr.T


    def exp_data(self):
        data_feature = self.data.values

        if self.normalize:
            data_feature = self.data_normalize(data_feature)

        data_feature = data_feature.astype(np.float32)

        return data_feature


@torch.jit.script
def pad2batch(pad):
    """
    Convert padded indices into batch format.
    Example:
    pad = [[0,2,3],[1,4,5],[6,7,-1]] -> batch = [0,1,0,0,1,1,2,2]
    """
    batch = torch.arange(pad.shape[0]).reshape(-1, 1)
    batch = batch[:, torch.zeros(pad.shape[1], dtype=torch.int64)]
    batch = batch.to(pad.device).flatten()
    pos = pad.flatten()
    idx = pos >= 0
    return batch[idx], pos[idx]


