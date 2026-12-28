import time

import numpy as np
import torch


class operate():
    def train(self, epoch, loss_trn, net, optimizer, scheduler, trn_loader, criterion):
        start = time.time()
        device = next(net.parameters()).device
        net.train()  # train mode
        epochavg_loss = 0.0
        correct = 0
        total = 0
        for idx, (X_spat_L, X_spat_S, y_target) in enumerate(trn_loader):
            X_spat_L = X_spat_L.float().to(device)
            X_spat_S = X_spat_S.float().to(device)
            y_target = y_target.long().to(device)

            y_pred = net(X_spat_L, X_spat_S)
            loss = criterion(y_pred, y_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epochavg_loss += loss.item()
            correct += (y_pred.argmax(dim=1) == y_target).sum().item()
            total += y_target.shape[0]
        scheduler.step()
        end = time.time()
        print('train epoch:{},train loss:{},correct/total:{:.4f}%,time:{:.1f}s'.format(
            epoch, epochavg_loss / (idx + 1), 100 * correct / total, end - start))
        loss_trn.append(epochavg_loss / (idx + 1))

        return loss_trn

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
        if FLAG == 'VAL':
            print('Over all validation loss:', inf_loss, 'Average loss:', avg_inf_loss,
                  'correct/total:{:.4f}%'.format(100 * correct / total))
        if FLAG == 'TEST':
            print('Over all testing loss:', inf_loss, 'Average loss:', avg_inf_loss,
                  'correct/total:{:.4f}%'.format(100 * correct / total))
        return np.concatenate(preds)
