import torch
import numpy as np
from torch.optim import Adam
import gc
from arg_setting import settings
from res_gcn import ResGCN
from utils import load_data
from model import CLP
import random
from train import train_model

def Create_model(args, data):

    args.latent_dim = [32]*args.n
    model = CLP(args.aggregator,
                input_dim=args.dimensions,
                latent_dim=args.latent_dim,
                decoder_dim=args.decoder_dim,
                with_dropout=args.dropout,
                dataset=data,
                n=args.n)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    return model, optimizer



def main(exp_path, file_path):
    args = settings()
    # Determine whether to use CUDA
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    # random.seed(args.seed)
    # torch.manual_seed(args.seed)
    # np.random.seed(args.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    # load data
    dataset666, train_loader666, test_loader666 = load_data(args, exp_path, file_path)
    # model initialization
    model, optimizer = Create_model(args, train_loader666)
    auc, auprc = train_model(model, optimizer, dataset666, train_loader666, test_loader666, args, device, file_path)
    print("AUROC: ", auc)
    print("AUPRC: ", auprc)


net = 'Non-Specific'
data = "hESC"
num = 500
exp_path = 'Benchmark Dataset/' + net + ' Dataset/' + data + '/TFs+' + str(num)
file_path = 'Benchmark Dataset/data/' + net + '/' + data + ' ' + str(num)
main(exp_path, file_path)

