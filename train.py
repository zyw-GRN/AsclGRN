import copy
import time
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve, auc


def train_model(model, optimizer, dataset, train_loader, test_loader, args, device, file_path):

    loss_history = []
    if args.cuda:
        model.to(device)
        dataset.to(device)

    start = time.time()
    max_auc = 0
    model_max = copy.deepcopy(model)

    print('Start Training...')
    for epoch in range(args.epochs):
        t = time.time()
        # print(f'-------- Epoch {epoch + 1} --------')
        y_pred_train = []
        y_label_train = []
        for data in train_loader:
            if args.cuda:
                data = data.to(device)
            label = data.y
            node_pairs = data.node_pair
            node_pairs = torch.stack([node_pairs[0::2], node_pairs[1::2]], dim=0).cpu().numpy()

            model.train()
            optimizer.zero_grad()
            output, loss_train = model(dataset, data, node_pairs)
            # Backpropagation
            loss_train.backward()
            optimizer.step()
            # Track training prediction/label for AUROC
            y_label_train += label.cpu().numpy().flatten().tolist()
            y_pred_train += output[:, 1].flatten().tolist()
            loss_history.append(loss_train.cpu().item())

        # Compute training AUROC
        roc_train = roc_auc_score(y_label_train, y_pred_train)

        # Validation
        roc_val, prc_val, loss_val = test(model, test_loader, dataset, args, device)

        if roc_val > max_auc:
            model_max = copy.deepcopy(model)
            max_auc = roc_val

        print(f'epoch: {epoch + 1:04d}',
              f'loss_train: {loss_train.item():.5f}',
              f'auroc_train: {roc_train:.5f}',
              f'loss_val: {loss_val.item():.5f}',
              f'auroc_val: {roc_val:.5f}',
              f'auprc_val: {prc_val:.5f}',
              f'time: {time.time() - t:.5f}s')

    end = time.time()
    print("Optimization Finished!")
    print(f"Total time elapsed: {end - start:.4f}s")

    torch.save(model_max, file_path+'/model.pth')
    auroc_test, prc_test, loss_test = test(model_max, test_loader, dataset, args, device)
    print(f'loss_test: {loss_test.item():.5f}',
          f'auroc_test: {auroc_test:.5f}',
          f'auprc_test: {prc_test:.5f}')

    return auroc_test, prc_test




def test(model, loader, dataset, args, device):
    model.eval()
    y_pred = []
    y_label = []

    with torch.no_grad():
        for test_data in loader:

            if args.cuda:
                test_data = test_data.to(device)
            label = test_data.y
            node_pairs = test_data.node_pair
            node_pairs = torch.stack([node_pairs[0::2], node_pairs[1::2]], dim=0).cpu().numpy()

            output, loss = model(dataset, test_data, node_pairs)
            y_label += label.flatten().tolist()
            y_pred += output[:, 1].flatten().tolist()
        outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])

    return roc_auc_score(y_label, y_pred), \
           average_precision_score(y_label, y_pred), \
           loss
