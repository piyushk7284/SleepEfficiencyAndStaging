import torch

from pulseppg.nets.ResNet1D.ResNet1D_Net import Net as ResNet1D_Net
from pulseppg.nets.CrossAttn.CrossAttn_Net import Net as CrossAttn_Net

class RelCon_Model(torch.nn.Module):
    encoder_name_to_net = {
            "ResNet1D": ResNet1D_Net,
    }
    motifdist_name_to_net = {
            "CrossAttn": CrossAttn_Net,
    }

    def __init__(self, encoder_config, motifdist_model_config, **kwargs):
        super(RelCon_Model, self).__init__(**kwargs)

        self.encoder_net = self.encoder_name_to_net[encoder_config["name"]](**encoder_config["params"])
        self.motifdist_net = self.motifdist_name_to_net[motifdist_model_config["name"]](**motifdist_model_config["params"])

    def forward(self, x):
        pass