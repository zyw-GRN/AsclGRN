import copy
import argparse
import random
import numpy as np
import os
import pandas as pd
import networkx as nx

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.datasets import TUDataset
from torch_geometric.data import DataLoader
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.nn import GCNConv, GAE, VGAE
from torch_geometric.utils import to_undirected, add_self_loops, remove_self_loops, negative_sampling, subgraph

class GIN_NodeWeightEncoder(torch.nn.Module):
    def __init__(self, dataset, dim, add_mask=False, n=None):
        super().__init__()

        num_features = dataset.dataset[0].num_features
        num_features = 32*n

        nn1 = Sequential(Linear(num_features, dim), ReLU(), Linear(dim, dim))
        self.conv1 = GINConv(nn1)
        self.bn1 = torch.nn.BatchNorm1d(dim)
        nn5 = None
        if add_mask == True:
            nn5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, 3))
            self.conv5 = GINConv(nn5)
            self.bn5 = torch.nn.BatchNorm1d(3)
        else:
            nn5 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, 2))
            self.conv5 = GINConv(nn5)
            self.bn5 = torch.nn.BatchNorm1d(2)
    
    def forward(self, data):        
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.bn1(x)
        x = F.relu(self.conv5(x, edge_index))
        x = self.bn5(x)
        return x

class ViewGenerator(VGAE):
    def __init__(self, dataset, dim, encoder, add_mask=False, n=None):
        self.add_mask = add_mask
        encoder = encoder(dataset, dim, self.add_mask, n=n)
        super().__init__(encoder=encoder)

    def forward(self, data_in, requires_grad):
        data = copy.deepcopy(data_in)
        
        x, edge_index = data.x, data.edge_index
        edge_attr = None
        if data.edge_attr is not None:
            edge_attr = data.edge_attr

        data.x = data.x.float()
        x = x.float()
        x.requires_grad = requires_grad
        
        p = self.encoder(data)
        sample = F.gumbel_softmax(p, hard=True)

        real_sample = sample[:, 0]
        attr_mask_sample = None
        if self.add_mask == True:
            attr_mask_sample = sample[:, 2]
            keep_sample = real_sample + attr_mask_sample
        else:
            keep_sample = real_sample
        
        keep_idx = torch.nonzero(keep_sample, as_tuple=False).view(-1,)
        edge_index, edge_attr = subgraph(keep_idx, edge_index, edge_attr, num_nodes=data.num_nodes)
        x = x * keep_sample.view(-1, 1)

        if self.add_mask == True:
            attr_mask_idx = attr_mask_sample.bool()
            token = data.x.detach().mean()
            x[attr_mask_idx] = token

        data.x = x
        data.edge_index = edge_index
        if data.edge_attr is not None:
            data.edge_attr = edge_attr
        
        return keep_sample, data


