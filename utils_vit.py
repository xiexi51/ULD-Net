class CustomSettings:
    def __init__(self, relu_type, poly_weight_inits, poly_factors, prune_type, prune_1_1_kernel, norm_type, cheb_params, 
                 training_use_cheb, var_norm_boundary, ln_momentum, ln_use_quad, k, mu, ln_norm_type, act_degree, ln_trainable_quad_finetune, ln_quad_coeffs, 
                 ln_quad_finetune_factors, ln_x_scaler, ln_group_size, relu_dropout, drop_rate, var_norm_scaler):
        self.relu_type = relu_type
        self.poly_weight_inits = poly_weight_inits
        self.poly_factors = poly_factors
        self.prune_type = prune_type
        self.prune_1_1_kernel = prune_1_1_kernel
        self.norm_type = norm_type
        self.cheb_params = cheb_params
        self.training_use_cheb = training_use_cheb
        self.var_norm_boundary = var_norm_boundary
        self.ln_momentum = ln_momentum
        self.ln_use_quad = ln_use_quad

        self.k = k
        self.mu = mu
        self.ln_norm_type = ln_norm_type
        self.act_degree = act_degree

        self.ln_trainable_quad_finetune = ln_trainable_quad_finetune
        self.ln_quad_coeffs = ln_quad_coeffs
        self.ln_quad_finetune_factors = ln_quad_finetune_factors
        self.ln_x_scaler = ln_x_scaler
        self.ln_group_size = ln_group_size
        self.relu_dropout = relu_dropout
        self.drop_rate = drop_rate
        self.var_norm_scaler = var_norm_scaler