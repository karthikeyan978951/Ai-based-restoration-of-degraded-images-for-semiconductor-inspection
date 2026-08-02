import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.models import vgg19, VGG19_Weights

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self.create_window(window_size, self.channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        import numpy as np
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = self.create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel

        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return 1 - ssim_map.mean()
        else:
            return 1 - ssim_map.mean(1).mean(1).mean(1)

class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        self.layers = nn.Sequential(*list(vgg.children())[:35]).eval()
        for param in self.layers.parameters():
            param.requires_grad = False

    def forward(self, x, y):
        # Grayscale to RGB for VGG
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)
        
        x_vgg = self.layers(x)
        y_vgg = self.layers(y)
        return F.l1_loss(x_vgg, y_vgg)

class EdgeLoss(nn.Module):
    def __init__(self):
        super(EdgeLoss, self).__init__()
        kernel_x = torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).unsqueeze(0).unsqueeze(0)
        kernel_y = torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).unsqueeze(0).unsqueeze(0)
        self.weight_x = nn.Parameter(data=kernel_x, requires_grad=False)
        self.weight_y = nn.Parameter(data=kernel_y, requires_grad=False)

    def forward(self, x, y):
        x_grad_x = F.conv2d(x, self.weight_x, padding=1)
        x_grad_y = F.conv2d(x, self.weight_y, padding=1)
        y_grad_x = F.conv2d(y, self.weight_x, padding=1)
        y_grad_y = F.conv2d(y, self.weight_y, padding=1)
        
        loss = F.l1_loss(x_grad_x, y_grad_x) + F.l1_loss(x_grad_y, y_grad_y)
        return loss

class TotalLoss(nn.Module):
    def __init__(self, config):
        super(TotalLoss, self).__init__()
        self.l1_weight = config['losses']['l1_weight']
        self.ssim_weight = config['losses']['ssim_weight']
        self.perceptual_weight = config['losses']['perceptual_weight']
        self.edge_weight = config['losses']['edge_weight']
        
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.perceptual = PerceptualLoss()
        self.edge = EdgeLoss()

    def forward(self, sr, hr):
        loss_l1 = self.l1(sr, hr) * self.l1_weight
        loss_ssim = self.ssim(sr, hr) * self.ssim_weight
        loss_perceptual = self.perceptual(sr, hr) * self.perceptual_weight
        loss_edge = self.edge(sr, hr) * self.edge_weight
        
        total_loss = loss_l1 + loss_ssim + loss_perceptual + loss_edge
        
        return total_loss, {
            'l1': loss_l1.item(),
            'ssim': loss_ssim.item(),
            'perceptual': loss_perceptual.item(),
            'edge': loss_edge.item(),
            'total': total_loss.item()
        }
