import torch
import torch.nn as nn
from torch.nn import functional as F
from timm.models.layers import trunc_normal_
import math

from models.CMM.Cross_Model_Mamba import CrossMamba_
from models.CMM.Cross_Model_Mamba import PatchEmbed
from models.VMamba.classification.models import build_vssm_model
from models.VMamba.classification.config import get_config,load_config_from_yaml
from options import opt
from utils import Spatial_Attention_Module, Channel_Attention_Module_Conv
import os

TRAIN_SIZE = 1024

class Net(nn.Module):
    def __init__(self, channel=32, num_classes=2,train_size=1280):
        super(Net, self).__init__()
        self.num_classes = num_classes # 存储类别数

        # todo 1 Backbone model
        self.rgb_config = get_config(opt)
        self.depth_config = load_config_from_yaml("/root/AMFT/models/VMamba/vmambav2v_depth.yaml")
        self.encoder_rgb = build_vssm_model(self.rgb_config)
        self.encoder_depth = build_vssm_model(self.depth_config)
        if opt.pre:
              if os.path.isfile(opt.pre):
                print("=> loading checkpoint '{}'".format(opt.pre))
                checkpoint = torch.load(opt.pre)
                self.encoder_rgb.load_state_dict(checkpoint['model'], strict=False)
                self.encoder_depth.load_state_dict(checkpoint['model'], strict=False)
                print("=> loaded checkpoint")
        
        self.rawD_to_token1 = PatchEmbed(in_chans=48, embed_dim=96, patch_size=1, stride=1)
        self.rgb_to_token1 = PatchEmbed(in_chans=96, embed_dim=96, patch_size=1, stride=1)
        self.deep_fusion1 = CrossMamba_(96)

        self.rawD_to_token2 = PatchEmbed(in_chans=48, embed_dim=96, patch_size=1, stride=1)
        self.rgb_to_token2 = PatchEmbed(in_chans=96, embed_dim=96, patch_size=1, stride=1)
        self.deep_fusion2 = CrossMamba_(96)

        self.rawD_to_token3 = PatchEmbed(in_chans=96, embed_dim=192, patch_size=1, stride=1)
        self.rgb_to_token3 = PatchEmbed(in_chans=192, embed_dim=192, patch_size=1, stride=1)
        self.deep_fusion3 = CrossMamba_(192)

        self.rawD_to_token4 = PatchEmbed(in_chans=192, embed_dim=384, patch_size=1, stride=1)
        self.rgb_to_token4 = PatchEmbed(in_chans=384, embed_dim=384, patch_size=1, stride=1)
        self.deep_fusion4 = CrossMamba_(384)

        self.align_depth5 = nn.Conv2d(in_channels=384, out_channels=768, kernel_size=1, stride=1, padding=0)

        # --- 解码器模块 ---
        self.mcm4 = MCM_Enhanced(inc=768, outc=384, num_classes=self.num_classes, upsample=True, train_size=train_size)
        self.mcm3 = MCM_Enhanced(inc=384, outc=192, num_classes=self.num_classes, upsample=True, train_size=train_size)
        self.mcm2 = MCM_Enhanced(inc=192, outc=96, num_classes=self.num_classes, upsample=True, train_size=train_size)
        self.mcm1 = MCM_Enhanced(inc=96, outc=96, num_classes=self.num_classes, upsample=False, train_size=train_size)

        # 最终的预测头
        self.predtrans = nn.Sequential(
            nn.Conv2d(in_channels=768, out_channels=768, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(768),
            nn.GELU(),
            nn.Conv2d(in_channels=768, out_channels=self.num_classes, kernel_size=1, stride=1)
        )
        self.train_size = train_size
        
    def forward(self, x_rgb, x_depth, gts=None):
        # --- 1. Encoder ---
        x_depth = x_depth.repeat(1, 3, 1, 1)
        x1_rgb, x2_rgb, x3_rgb, x4_rgb, x5_rgb = self.encoder_rgb(x_rgb)
        x1_depth, x2_depth, x3_depth, x4_depth, x5_depth = self.encoder_depth(x_depth)

        # --- 2. Multi-level Fusion ---
        x1_rgb_token = self.rgb_to_token1(x1_rgb)
        x1_depth_token = self.rawD_to_token1(x1_depth)
        x1_fusion = self.deep_fusion1(x1_rgb_token, x1_depth_token)

        x2_rgb_token = self.rgb_to_token2(x2_rgb)
        x2_depth_token = self.rawD_to_token2(x2_depth)
        x2_fusion = self.deep_fusion2(x2_rgb_token, x2_depth_token)
   
        x3_rgb_token = self.rgb_to_token3(x3_rgb)
        x3_depth_token = self.rawD_to_token3(x3_depth)
        x3_fusion = self.deep_fusion3(x3_rgb_token, x3_depth_token)
 
        x4_rgb_token = self.rgb_to_token4(x4_rgb)
        x4_depth_token = self.rawD_to_token4(x4_depth)
        x4_fusion = self.deep_fusion4(x4_rgb_token, x4_depth_token)
 
        x5_depth_aligned = self.align_depth5(x5_depth)        
        x5_fusion = x5_rgb + x5_depth_aligned

        # --- 3. Decoder ---
        # 无论训练还是评估，都执行解码过程
        
        pred_5 = F.interpolate(self.predtrans(x5_fusion), size=(self.train_size, self.train_size), mode="bilinear", align_corners=False)       
       
        
       
        if not self.training:
            attention_maps = {}
            pred_4, xf_4, sa4, ca4 = self.mcm4(x4_fusion, x5_fusion)
            attention_maps['mcm4_spatial'] = sa4
            attention_maps['mcm4_channel'] = ca4

            pred_3, xf_3, sa3, ca3 = self.mcm3(x3_fusion, xf_4)
            attention_maps['mcm3_spatial'] = sa3
            attention_maps['mcm3_channel'] = ca3

            pred_2, xf_2, sa2, ca2 = self.mcm2(x2_fusion, xf_3)
            attention_maps['mcm2_spatial'] = sa2
            attention_maps['mcm2_channel'] = ca2
            
            pred_1, xf_1, sa1, ca1 = self.mcm1(x1_fusion, xf_2)
            attention_maps['mcm1_spatial'] = sa1
            attention_maps['mcm1_channel'] = ca1
        else:
            # 在training模式下，MCM_Enhanced只返回2个值
            pred_4, xf_4 = self.mcm4(x4_fusion, x5_fusion)
            pred_3, xf_3 = self.mcm3(x3_fusion, xf_4)
            pred_2, xf_2 = self.mcm2(x2_fusion, xf_3)
            pred_1, xf_1 = self.mcm1(x1_fusion, xf_2)
        
        # --- 4. 返回逻辑 ---
        # 总是返回5个预测值，这与您的 train 和 test 函数的期望完全匹配
        predictions = [pred_1, pred_2, pred_3, pred_4, pred_5]

        if self.training:
            # 训练时，返回5个预测（您的train函数会解包）
            return pred_1, pred_2, pred_3, pred_4, pred_5
        else:
            # 评估时，额外返回注意力图字典
            return predictions, attention_maps
    

    def _make_agant_layer(self, inplanes, planes):
        layers = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )
        return layers

    def _make_transpose(self, block, planes, blocks, stride=1):
        upsample = None
        if stride != 1:
            upsample = nn.Sequential(
                nn.ConvTranspose2d(self.inplanes, planes,
                                   kernel_size=2, stride=stride,
                                   padding=0, bias=False),
                nn.BatchNorm2d(planes),
            )
        elif self.inplanes != planes:
            upsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

        layers = []

        for i in range(1, blocks):
            layers.append(block(self.inplanes, self.inplanes))

        layers.append(block(self.inplanes, planes, stride, upsample))
        self.inplanes = planes

        return nn.Sequential(*layers)



# Decoder

class MCM_Enhanced(nn.Module):
    """
    Enhanced MCM (Multi-scale Context Module) with dual attention.
    Implements the "Spatial Guide + Channel Enhance" strategy.
    """
    def __init__(self, inc, outc, num_classes, upsample=True, train_size=192):
        #super().__init__()
        super(MCM_Enhanced, self).__init__() 
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True) if upsample else nn.Identity()
        self.train_size = train_size
        
        # Original convolutional blocks
        self.rc = nn.Sequential(
            nn.Conv2d(in_channels=inc, out_channels=outc, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(outc),
            nn.GELU()
        )
        self.rc2 = nn.Sequential(
            nn.Conv2d(in_channels=outc * 2, out_channels=outc, kernel_size=3, padding=1),
            nn.BatchNorm2d(outc),
            nn.GELU()
        )
        
        # Prediction head
        self.predtrans = nn.Sequential(
            nn.Conv2d(in_channels=outc, out_channels=outc, kernel_size=3, padding=1),
            nn.BatchNorm2d(outc),
            nn.GELU(),
            nn.Conv2d(in_channels=outc, out_channels=num_classes, kernel_size=1)
        )

        # --- Instantiate Attention Modules ---
        self.spatial_attention = Spatial_Attention_Module(kernel_size=7)
        self.channel_attention = Channel_Attention_Module_Conv(channels=outc)

        self.apply(self._init_weights)

    def forward(self, x1, x2):
        # 1. Process high-level feature
        x2_upsample = self.upsample(x2)  
        x2_rc = self.rc(x2_upsample)  

        #x1_att_enhanced, spatial_map = self.spatial_attention(x1)
        # --- Stage 1: Spatial Attention Guidance ---
        # Use high-level feature to generate a spatial mask (spotlight)
        spatial_map = self.spatial_attention(x2_rc)
        # Apply the spotlight to the low-level feature to suppress background
        x1_att = x1 * spatial_map
        
        # --- Feature Fusion ---
        # Fuse the spatially-guided low-level feature with the high-level feature
        shortcut = x2_rc
        x_cat = torch.cat((x1_att, x2_rc), dim=1)  
        x_mul = torch.mul(x1_att, x2_rc)
        x_forward = self.rc2(x_cat)  
        x_forward = x_forward + shortcut + x_mul

        #--- Stage 2: Channel Attention Enhancement ---
        #Recalibrate the channels of the fused feature
        x_forward_att, channel_map = self.channel_attention(x_forward)
        
        # --- Prediction ---
        # Use the final enhanced feature to make a prediction
        pred = F.interpolate(self.predtrans(x_forward_att), size=(self.train_size, self.train_size), mode="bilinear", align_corners=True)
        
        # # Pass the enhanced feature to the next decoder stage
        # return pred, x_forward_att
        self.spatial_attention_map = spatial_map  # 保存空间注意力图 # 修改点1： 在这保存
        self.channel_attention_weights = channel_map  # 修改点1：  通道注意力信息

          # --- 关键修改：根据模型是否处于训练模式，返回不同的内容 ---
        if self.training:
            # 训练时，只返回需要的结果
            return pred, x_forward_att
        else:
            # 推理/评估时，额外返回注意力图
            return pred, x_forward_att, spatial_map, channel_map

    def _init_weights(self, m):
        # Paste your weight initialization logic here
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

