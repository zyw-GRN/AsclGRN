import math
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
import numpy as np
import random
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn import TransformerConv
from utils import pad2batch, loss_cl
from torch.nn.utils.rnn import pad_sequence
from res_gcn import ResGCN
from view_generator import ViewGenerator, GIN_NodeWeightEncoder

class CLP(nn.Module):
    def __init__(self, aggregator, input_dim, latent_dim=None, decoder_dim=64, with_dropout=False, dataset=None, n=None):
        super(CLP, self).__init__()
        conv = gnn.GCNConv  # Change here to use different GNN layers like GraphConv or SAGEConv

        if latent_dim is None:
            self.latent_dim = [32, 32, 32]
        else:
            self.latent_dim = latent_dim

        self.conv_params = nn.ModuleList()
        self.conv_params.append(conv(input_dim, self.latent_dim[0], cached=False, improved=True))
        for i in range(1, len(self.latent_dim)):
            self.conv_params.append(conv(self.latent_dim[i - 1], self.latent_dim[i], cached=False, improved=True))

        latent_size = sum(self.latent_dim*4)
        self.with_dropout = with_dropout

        self.decoder1 = nn.Linear(latent_size, decoder_dim)

        self.decoder2 = nn.Linear(decoder_dim, 2)
        self.res_gcn = ResGCN(dataset, hidden=128, num_feat_layers=1, num_conv_layers=2,
                          num_fc_layers=2, gfn=False, collapse=False,
                          residual=True, res_branch='BNConvReLU',
                          global_pool=['sum', 'gating'], dropout=0.05,
                          edge_norm=True, n=n)
        self.view_gen1 = ViewGenerator(dataset, 128, GIN_NodeWeightEncoder, add_mask=True, n=n)
        self.view_gen2 = ViewGenerator(dataset, 128, GIN_NodeWeightEncoder, add_mask=True, n=n)
        self.s1 = nn.Parameter(torch.tensor(0.0))
        self.s2 = nn.Parameter(torch.tensor(0.0))
        self.s3 = nn.Parameter(torch.tensor(0.0))

    def Predict(self, data, idx):
        # Perform multi-layer GCN encoding
        x, edge_index = data.x, data.edge_index
        cur_message_layer = x
        cat_message_layers = []

        for lv in range(len(self.latent_dim)):
            cur_message_layer = self.conv_params[lv](cur_message_layer, edge_index)
            cur_message_layer = torch.tanh(cur_message_layer)
            cat_message_layers.append(cur_message_layer)


        cur_message_layer = torch.cat(cat_message_layers, 1)
        # cur_message_layer = self.conv(cur_message_layer, edge_index)
        chushi_entiy1 = x[idx[0]]
        chushi_entiy2 = x[idx[1]]
        chushi_entity = torch.cat((chushi_entiy1, chushi_entiy2), dim=1)
        # Extract node embeddings for a pair of nodes
        entity1 = cur_message_layer[idx[0]]
        entity2 = cur_message_layer[idx[1]]
        add = entity1 + entity2
        product = entity1 * entity2
        concatenate = torch.cat((entity1, entity2), dim=1)
        feature = torch.cat((add, product, concatenate), dim=1)

        log = F.relu(self.decoder1(feature))
        if self.with_dropout:
            log1 = F.dropout(log, training=self.training)
        log2 = self.decoder2(log1)
        log3 = F.log_softmax(log2, dim=1)
        return log3, cur_message_layer, feature, log1, chushi_entity

    def forward(self, dataset, data, node_pairs):
        output, node_emb, feature, log, chushi_entity = self.Predict(dataset, node_pairs)
        data.x = node_emb[data.nodes].detach().clone()

        sample1, view1 = self.view_gen1(data, True)
        sample2, view2 = self.view_gen2(data, True)

        output1 = self.res_gcn(view1)
        output2 = self.res_gcn(view2)

        loss1 = F.nll_loss(output1, data.y)
        loss2 = F.nll_loss(output2, data.y)
        cl_loss = loss_cl(output1, output2)
        loss = F.nll_loss(output, data.y)

        loss_train = (torch.exp(-self.s1) * (loss+loss1+loss2)/3 + self.s1 +
                      torch.exp(-self.s2) * cl_loss + self.s2)


        return output, loss_train
