import argparse


def settings():
    parser = argparse.ArgumentParser()

    # General settings
    parser.add_argument('--seed', type=int, default=24,
                        help='Random seed. Default is 24.')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disables CUDA training.')
    parser.add_argument('--aggregator', choices=['GCN', 'GIN'], default='GCN',
                        help='Message passing framework adopted in CLP. Default is GCN.')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Initial learning rate. Default is 5e-4.')
    parser.add_argument('--dropout', action='store_true', default=0.05,
                        help='Dropout rate (1 - keep probability). Default is 0.5.')
    parser.add_argument('--weight_decay', default=5e-4,
                        help='Weight decay (L2 loss on parameters) Default is 5e-4.')
    parser.add_argument('--batch', type=int, default=64,
                        help='Batch size. Default is 32.')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of epochs to train. Default is 15.')
    # GCN parameters
    parser.add_argument('--dimensions', type=int, default=128,
                        help='dimensions of feature. Default is 128.')
    parser.add_argument('--n', type=int, default=3,
                        help='number of GCN layers. Default is 3.')
    parser.add_argument('--latent-dim', default=None,
                        help='Number of hidden units for encoding layer 1 for CLP. Default is [32, 32, 32].')
    parser.add_argument('--decoder-dim', default=64,
                        help='Number of hidden units for encoding layer 2 for CLP. Default is 64.')
    parser.add_argument('--workers', type=int, default=0,
                        help='Number of parallel workers. Default is 0.')
    args = parser.parse_args()

    return args
