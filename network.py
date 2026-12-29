import time

import numpy as np
import torch


class operate():
    def inference(self, net, data_loader, criterion, FLAG='VAL'):
        device = next(net.parameters()).device
        net.eval()  # evaluation mode
        inf_loss = 0.0  # sum of per-sample losses
        correct = 0
        total = 0
        preds = []
        with torch.no_grad():
            for idx, (X_spat_L, X_spat_S, y_target) in enumerate(data_loader):
                X_spat_L = X_spat_L.float().to(device)
                X_spat_S = X_spat_S.float().to(device)
                y_target = y_target.long().to(device)
                y_score = net(X_spat_L, X_spat_S)
                loss = criterion(y_score, y_target)

                n = y_target.shape[0]
                inf_loss += loss.item() * n
                predicted = y_score.argmax(dim=1)
                correct += (predicted == y_target).sum().item()
                total += n

                preds.append(predicted.cpu().numpy() + 1)  # back to 1-based class labels
                if FLAG == 'TEST' and idx % 200 == 0 and idx > 0:
                    print('test loss:{},{}/{}({:.2f}%),correct/total:{:.4f}%'.format(
                        loss.item(), total, len(data_loader.dataset),
                        100 * total / len(data_loader.dataset), 100 * correct / total))
        avg_inf_loss = inf_loss / total
        return np.concatenate(preds)
