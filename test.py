import torch
import torch.nn.functional as F
import sys
sys.path.append('./models')
import numpy as np
import os, argparse
import cv2
from models.AMFT_model import Net
from data import test_dataset


parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=1024, help='1024')
parser.add_argument('--gpu_id', type=str, default='0', help='select gpu id')
parser.add_argument('--test_path',type=str,default='/root/autodl-tmp/data_tom',help='test dataset path')
opt = parser.parse_args()

dataset_path = opt.test_path

# set device for test
if opt.gpu_id=='0':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print('USE GPU 0')
elif opt.gpu_id=='1':
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print('USE GPU 1')

#load the model
NUM_CLASSES = 2
model = Net(num_classes=NUM_CLASSES)
# Large epoch size may not generalize well. You can choose a good model to load according to the log file and pth files saved in ('./BBSNet_cpts/') when training.
model.load_state_dict(torch.load('/root/autodl-tmp/output_1/epoch_200.pth'))
model.cuda()
model.eval()

# test
test_datasets = ['tomato']

for dataset in test_datasets:
    save_path = './test_maps/ResNet50_1/' + dataset + '/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    current_dataset_path = os.path.join(dataset_path, dataset, 'RGBD_for_test')
    
    image_root = os.path.join(current_dataset_path, 'RGB/')
    gt_root = os.path.join(current_dataset_path, 'GT/')
    depth_root= os.path.join(current_dataset_path, 'depth/')
    
    test_loader = test_dataset(image_root, gt_root,depth_root, opt.testsize)
    for i in range(test_loader.size):
        image, gt, depth, name, image_for_post = test_loader.load_data()
        
        # 将原始 GT 加载为 NumPy 数组，用于获取原始尺寸
        gt_numpy = np.asarray(gt, np.float32)

        image = image.cuda()
        depth = depth.cuda()
        
        with torch.no_grad(): # 在测试时使用 no_grad() 是个好习惯
            # 1. 获取模型输出 logits，形状为 (1, 2, H, W)
            res_logits, _, _, _, _ = model(image, depth)
            
            # 2. (修正警告) 使用 interpolate 替代 upsample
            res_logits = F.interpolate(res_logits, size=gt_numpy.shape, mode='bilinear', align_corners=False)
            
            # 3. (核心修改) 使用 argmax 获取预测的类别图
            #    沿着通道维度(dim=1)找到最大值的索引（0或1）
            #    输出形状: (1, H, W)
            pred_map = torch.argmax(res_logits, dim=1)
            
            # 4. 转换为 NumPy 数组并处理形状
            #    .squeeze() 去掉批次维度 -> (H, W)
            #    .astype(np.uint8) 转换为 OpenCV 喜欢的8位无符号整数
            pred_map_numpy = pred_map.cpu().numpy().squeeze().astype(np.uint8)
            
            # 5. (可视化) 将类别索引映射为颜色值
            #    这里我们将类别0映射为像素值0(黑色)，类别1映射为像素值255(白色)
            #    如果 pred_map_numpy 中有大于1的值，需要相应处理
            pred_map_numpy[pred_map_numpy == 1] = 255
            # 其他类别可以映射为不同的灰色值，如 pred_map_numpy[pred_map_numpy == 2] = 128

        # 6. 保存最终的单通道灰度图
        save_file_path = os.path.join(save_path, name)
        print('save img to: ', save_file_path)
        cv2.imwrite(save_file_path, pred_map_numpy)
        
    print('Test Done!')
