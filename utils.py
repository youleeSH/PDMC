import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision import datasets
import torch.nn as nn
from scipy.spatial.distance import cdist
import numpy as np
from data_loader import mnist, svhn, usps, office31
from torch.autograd import grad
from itertools import chain
import random


def digit_load(args): 
    train_bs = args.batch_size
    if args.trans == 's2m':
        train_source = svhn.SVHN(args.dataset_root + '/svhn/', split='train', download=True,
                transform=transforms.Compose([
                    transforms.Resize(32),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ]))
        test_source = svhn.SVHN(args.dataset_root + '/svhn/', split='test', download=True,
                transform=transforms.Compose([
                    transforms.Resize(32),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ]))  
        train_target = mnist.MNIST_idx(args.dataset_root + '/mnist/', train=True, download=True,
                transform=transforms.Compose([
                    transforms.Resize(32),
                    transforms.Lambda(lambda x: x.convert("RGB")),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ]))      
        test_target = mnist.MNIST(args.dataset_root + '/mnist/', train=False, download=True,
                transform=transforms.Compose([
                    transforms.Resize(32),
                    transforms.Lambda(lambda x: x.convert("RGB")),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ]))
    elif args.trans == 'u2m':
        train_source = usps.USPS(args.dataset_root + '/usps/', train=True, download=True,
                transform=transforms.Compose([
                    transforms.RandomCrop(28, padding=4),
                    transforms.RandomRotation(10),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))
        test_source = usps.USPS(args.dataset_root + '/usps/', train=False, download=True,
                transform=transforms.Compose([
                    transforms.RandomCrop(28, padding=4),
                    transforms.RandomRotation(10),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))    
        train_target = mnist.MNIST_idx(args.dataset_root + '/mnist/', train=True, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))    
        test_target = mnist.MNIST(args.dataset_root + '/mnist/', train=False, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))
    elif args.trans == 'm2u':
        train_source = mnist.MNIST(args.dataset_root + '/mnist/', train=True, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))
        test_source = mnist.MNIST(args.dataset_root + '/mnist/', train=False, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))

        train_target = usps.USPS_idx(args.dataset_root + '/usps/', train=True, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))
        test_target = usps.USPS(args.dataset_root + '/usps/', train=False, download=True,
                transform=transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ]))
    dset_loaders = {}
    dset_loaders["source_train"] = DataLoader(train_source, batch_size=train_bs, shuffle=True, 
        num_workers=args.num_workers, drop_last=False)
    dset_loaders["source_test"] = DataLoader(test_source, batch_size=train_bs*2, shuffle=True, 
        num_workers=args.num_workers, drop_last=False)
    dset_loaders["target_train"] = DataLoader(train_target, batch_size=train_bs, shuffle=True, 
        num_workers=args.num_workers, drop_last=False)
    dset_loaders["target_train_no_shuff"] = DataLoader(train_target, batch_size=train_bs, shuffle=False, 
        num_workers=args.num_workers, drop_last=False)
    dset_loaders["target_test"] = DataLoader(test_target, batch_size=train_bs*2, shuffle=False, 
        num_workers=args.num_workers, drop_last=False)
        
    return dset_loaders

def office31_load(args):
    train_bs = args.batch_size
    source = args.trans.split("2")[0]
    target = args.trans.split("2")[1]

    dset_loaders = {}
    dset_loaders["source_train"] = office31.get_office_dataloader(source,train_bs,True)
    dset_loaders["source_test"] = office31.get_office_dataloader(source,train_bs,True)
    dset_loaders["target_train"] = office31.get_office_dataloader(target,train_bs,True)
    dset_loaders["target_train_no_shuff"] = office31.get_office_dataloader(target,train_bs,False)
    dset_loaders["target_test"] = office31.get_office_dataloader(target,train_bs,True)
    
    return dset_loaders

def init_weights_orthogonal(m):
    if type(m) == nn.Conv2d:
        nn.init.orthogonal_(m.weight)
    if type(m) == nn.Linear:
        nn.init.orthogonal_(m.weight)

def init_weights_xavier_normal(m):
    if type(m) == nn.Conv2d:
        nn.init.xavier_normal(m.weight)
    if type(m) == nn.Linear:
        nn.init.xavier_normal(m.weight)
        
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.01)
        m.bias.data.normal_(0.0, 0.01)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.01)
        m.bias.data.fill_(0)
    elif classname.find('Linear') != -1:
        m.weight.data.normal_(0.0, 0.01)
        m.bias.data.normal_(0.0, 0.01)

def discrepancy(out1, out2):
    return torch.mean(torch.abs(F.softmax(out1)- F.softmax(out2)))

def discrepancy_matrix(out1, out2):
    out1 = F.softmax(out1,dim=1)
    out2 = F.softmax(out2,dim=1)
    mul = out1.transpose(0, 1).mm(out2)
    loss_dis = torch.sum(mul) - torch.trace(mul)
    return loss_dis

class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, num_classes, epsilon=0.1, use_gpu=True, size_average=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.use_gpu = use_gpu
        self.size_average = size_average
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, inputs, targets):
        log_probs = self.logsoftmax(inputs)
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).cpu(), 1)
        if self.use_gpu: targets = targets.cuda()
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        if self.size_average:
            loss = (- targets * log_probs).mean(0).sum()
        else:
            loss = (- targets * log_probs).sum(1)
        return loss

@torch.no_grad()
def gmm_posterior(h, pi, steps=1, reg=1e-5, eps=1e-8):

    if steps < 1 or reg <= 0:
        raise ValueError("steps >= 1 and reg > 0 required")
    n, K = pi.shape
    r = pi

    for _ in range(steps):

        # Initialization & M-step
        Nk = r.sum(dim=0)
        w = Nk / n
        mu = (r.T @ h) / (Nk[:, None] + eps)
        log_joint = torch.empty_like(r)

        for k in range(K):

            diff = h - mu[k]
            cov = diff.T @ (diff * r[:, k:k+1])
            cov /= Nk[k] + eps
            cov.diagonal().add_(reg)

            # E-step: Posterior calculation
            L = torch.linalg.cholesky(cov)
            z = torch.linalg.solve_triangular(
                L, diff.T, upper=False
            )
            mahal = z.square().sum(dim=0)

            log_det = 2 * L.diagonal().log().sum()

            # log(w_k * N(h_j | mu_k, Sigma_k))
            log_joint[:, k] = (
                w[k].log()
                - 0.5 * (mahal + log_det)
            )

        # Posterior probability
        r = F.softmax(log_joint, dim=1)

    return r

@torch.no_grad()          
def obtain_label(loader, netE, classifiers, args, c=None):

    netE.eval()

    for f in classifiers:
        f.eval()

    device = next(netE.parameters()).device

    n = len(loader.dataset)

    seen = torch.zeros(
        n, dtype=torch.bool, device=device
    )

    y = torch.empty(
        n, dtype=torch.long, device=device
    )

    for i, (images, labels, idx) in enumerate(loader):

        images = images.to(device)
        feat = netE(images)
        logits = sum(f(feat) for f in classifiers)
        feat = feat.float()

        ones = feat.new_ones((feat.size(0), 1))
        h_batch = torch.cat([feat, ones], dim=1)
        h_batch = F.normalize(h_batch, p=2, dim=1)

        if i == 0:

            h = h_batch.new_empty(
                (n, h_batch.size(1))
            )

            pi = h_batch.new_empty(
                (n, logits.size(1))
            )

        idx = idx.to(device).long().reshape(-1)
        h[idx] = h_batch
        pi[idx] = F.softmax(logits.float(), dim=1)
        y[idx] = labels.to(device).long().reshape(-1)
        seen[idx] = True

    if n == 0 or not seen.all():
        raise ValueError(
            "Missing target samples in pseudo-label loader"
        )

    r = gmm_posterior(
        h,
        pi,
        steps=getattr(args, "gmm_steps", 1),
        reg=getattr(args, "gmm_reg", 1e-5),
    )

    pred_label = r.argmax(dim=1)

    before = (
        pi.argmax(dim=1) == y
    ).float().mean().item()

    after = (
        pred_label == y
    ).float().mean().item()

    print(
        f"Ensemble: {before:.2%} "
        f"-> GMM: {after:.2%}"
    )

    return pred_label.cpu().numpy()

def Entropy_div(input_):
    epsilon = 1e-5
    input_ = torch.mean(input_, 0) + epsilon
    entropy = input_ * torch.log(input_)
    entropy = torch.sum(entropy)
    return entropy 

def Entropy_condition(input_):
    bs = input_.size(0)
    entropy = -input_ * torch.log(input_ + 1e-5)
    entropy = torch.sum(entropy, dim=1).mean()
    return entropy 

def Entropy(input_):
    return Entropy_condition(input_) + Entropy_div(input_)

def Weighted_CrossEntropy(input_,labels):
    input_s = F.softmax(input_)
    entropy = -input_s * torch.log(input_s + 1e-5)
    entropy = torch.sum(entropy, dim=1)
    weight = 1.0 + torch.exp(-entropy)
    weight = weight / torch.sum(weight).detach().item()
    #print("cross:",nn.CrossEntropyLoss(reduction='none')(input_, labels))
    return torch.mean(weight * nn.CrossEntropyLoss(reduction='none')(input_, labels))

def js_divergence_par(p, q):
    m = 0.5 * (p + q)
    log_m = (m + 1e-5).log()
    kl_p = F.kl_div(log_m, p, reduction='none')
    kl_q = F.kl_div(log_m, q, reduction='none')
    return 0.5 * torch.sum(kl_p, dim=-1) + 0.5 * torch.sum(kl_q, dim=-1)

def pd_ss_par(outputs_s, labels_s, T = 10.0):
    batch_size = labels_s.size(0)
    if batch_size <= 1:
        return torch.tensor(0.0).cuda()

    q = F.softmax(outputs_s / T, dim = 1)
    label_mask = (labels_s.unsqueeze(0) == labels_s.unsqueeze(1))

    triu_mask = torch.triu(torch.ones(batch_size, batch_size, device=outputs_s.device), diagonal=1).bool()
    valid_mask = label_mask & triu_mask
    same_count = valid_mask.sum().item()

    if same_count > 0:
        i, k = torch.where(valid_mask)
        pd_ss_loss = js_divergence_par(q[i], q[k]).sum()
        return pd_ss_loss / same_count
    else:
        return torch.tensor(0.0).cuda()

def pd_st_par(outputs_s, labels_s, outputs_t, pseudo_labels_t, threshold = 0.8, T = 10.0):
    q_s = F.softmax(outputs_s / T, dim = 1)
    q_t = F.softmax(outputs_t / T, dim = 1)

    max_probs, _ = torch.max(F.softmax(outputs_t, dim = 1), dim = 1)

    target_mask = max_probs >= threshold
    label_mask = (labels_s.unsqueeze(1) == pseudo_labels_t.unsqueeze(0))
    valid_mask = label_mask & target_mask.unsqueeze(0)
    
    same_count = valid_mask.sum().item()
    if same_count > 0:
        s, t = torch.where(valid_mask)
        pd_st_loss = js_divergence_par(q_s[s], q_t[t]).sum()
        return pd_st_loss / same_count
    else:
        return torch.tensor(0.0).cuda()
