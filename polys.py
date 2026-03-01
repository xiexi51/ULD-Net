import torch
import torch.nn as nn
from utils import CustomSettings
class poly_act(nn.Module):
    def __init__(self, weight_inits, factors, act_degree, act_dropout):
        super().__init__()
        self.num_channels = None
        self.weight_inits = weight_inits
        self.factors = nn.Parameter(torch.FloatTensor(factors), requires_grad=False)
        self.act_degree = act_degree
        self.dropout = nn.Dropout2d(act_dropout)

        if len(weight_inits) != self.act_degree + 1:
            raise ValueError("weight_inits must be of length act_degree + 1")
        if len(factors) != self.act_degree + 1:
            raise ValueError("factors must be of length act_degree + 1")    
        
    
    def forward(self, x):
        if self.num_channels is None:
            self.num_channels = x.shape[1]
            initial_weights = torch.zeros(self.num_channels, self.act_degree + 1)
            for i, weight_init in enumerate(self.weight_inits):
                initial_weights[:, i] = weight_init  
            self.weight = nn.Parameter(initial_weights, requires_grad=True) 

        weights = self.weight.unsqueeze(-1).unsqueeze(-1)
        weights = weights.expand(-1, -1, x.size(2), x.size(3)) 
        y = weights[:, 0, :, :] * self.factors[0] 
        for d in range(self.act_degree):
            y = y * x + weights[:, d + 1, :, :] * self.factors[d + 1] 
        return self.dropout(y)
    

class PolyNorm(nn.Module):
    def __init__(self, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.is_setup = False
        self.number = 0
        self.use_running_var_mean = False

        self.k = 4
        self.mu = 2
        
        self.register_buffer('num_batches_tracked', torch.zeros(1))
        # self.running_var_mean = None

        self.normalized_shape = None
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        self.saved_var = None

        self.gain = None
        self.bias = None

    def setup(self, custom_settings: CustomSettings):
        self.is_setup = True

        self.k = custom_settings.k
        self.mu = custom_settings.mu

        self.filter_var_mean = self.k * self.mu
        self.g_2 = 1 / ( 4 * (self.k-1) * self.mu**(1 / 2) )
        self.g_3 = (5 - self.k) / ( 4 * self.mu**(1 / 2) ) 

    def forward(self, x: torch.Tensor):
        assert self.is_setup, "MyLayerNorm needs to be explicitly setup before forward pass."

        if self.normalized_shape is None:
            self.normalized_shape = x.size()[1:]
        
        if not hasattr(self, 'running_var_mean'):
            self.register_buffer('running_var_mean', torch.ones(1))
            if self.elementwise_affine:
                self.gain = nn.Parameter(torch.ones(self.normalized_shape))
                self.bias = nn.Parameter(torch.zeros(self.normalized_shape))        

        exponential_average_factor = 0.0

        if self.training:
            self.num_batches_tracked += 1
            exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            

        
        mean = x.mean(dim=[1,2,3], keepdim=True)
        mean_x2 = (x ** 2).mean(dim=[1,2,3], keepdim=True)
        var = mean_x2 - mean ** 2

        var_mean = var.mean(dim=0).squeeze()

        self.saved_var_mean = var_mean

        if self.training and self.filter_var_mean > 0:
            if (var_mean > self.running_var_mean * self.filter_var_mean).any():
                self.filter_var_mean_times = 1
                x_norm = (x - mean) / torch.sqrt(var + self.eps)
                if self.elementwise_affine:
                    x_norm = self.gain * x_norm + self.bias
                return x_norm
            else:
                self.filter_var_mean_times = 0
      
        _running_var_mean = self.running_var_mean 

        if False:
            x_norm = (x - mean) / torch.sqrt(var + self.eps)
        else:
            if self.training and not self.use_running_var_mean:
                final_var_mean = var_mean
            else:
                final_var_mean = _running_var_mean
            
            v = var / final_var_mean

            f_result = torch.sqrt(1 / (self.mu * v))
            g_result = (v - self.k) ** 2 * self.g_2 + self.g_3

            if self.training:
                g_result[v > self.k] = f_result[v > self.k]

            x_norm = (x - mean) * g_result * torch.sqrt(self.mu / final_var_mean)

        with torch.no_grad():
            if self.training:
                self.running_var_mean = (1 - exponential_average_factor) * self.running_var_mean + exponential_average_factor * self.saved_var_mean

        if self.elementwise_affine:
            x_norm = self.gain * x_norm + self.bias

        return x_norm
    

