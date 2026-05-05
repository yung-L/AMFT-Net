import os
import torch
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from torchvision.utils import make_grid
from tensorboardX import SummaryWriter
import logging
import torch.backends.cudnn as cudnn
import sys
import csv


# 确保模型和工具函数可以被正确导入
sys.path.append('./models')
from models.AMFT_model import Net , Net_EarlyFusion , Net_LateFusion , Net_ElementWiseMul
from data import get_loader, test_dataset
from utils import clip_gradient, adjust_lr
# 从 utils 导入指标计算函数
from utils import cal_fmeasure, detailed_cal_miou, DiceLoss
from options import opt

# --- 1. 设置GPU ---
if opt.gpu_id == '0':
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print('USE GPU 0')
elif opt.gpu_id == '1':
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print('USE GPU 1')
cudnn.benchmark = True

# --- 2. 初始化模型和优化器 ---
NUM_CLASSES = 2
# # 为了运行逐元素相乘实验，请使用下面这行
# print("--- Initializing model for ELEMENT-WISE MULTIPLICATION experiment ---")
# model = Net_ElementWiseMul(num_classes=NUM_CLASSES, train_size=opt.trainsize)
# # 为了运行晚期融合实验，请使用下面这行
# print("--- Initializing model for LATE FUSION experiment ---")
# model = Net_LateFusion(num_classes=NUM_CLASSES, train_size=opt.trainsize)
# # 为了运行早期融合实验，请使用下面这行
# print("--- Initializing model for EARLY FUSION experiment ---")
# model = Net_EarlyFusion(train_size=opt.trainsize)
# model = Net(num_classes=NUM_CLASSES,train_size=opt.trainsize)
model = Net()
if opt.load and os.path.exists(opt.load):
    model.load_state_dict(torch.load(opt.load))
    print('load model from ', opt.load)
model.cuda()
optimizer = torch.optim.Adam(model.parameters(), opt.lr)

# --- 3. 路径和日志设置 ---
save_path = opt.save_path
os.makedirs(save_path, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(save_path, 'train_log.log'),
    format='[%(asctime)s] - %(message)s',
    level=logging.INFO,
    filemode='a',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging.info("="*40)
logging.info("Starting a new training session")
logging.info(f"Config: {vars(opt)}")

# --- 4. 数据加载 ---
print("Loading data...")
train_loader = get_loader(opt.rgb_root, opt.gt_root, opt.depth_root, batchsize=opt.batchsize, trainsize=opt.trainsize)
test_loader = test_dataset(opt.test_rgb_root, opt.test_gt_root, opt.test_depth_root, opt.trainsize)
total_step = len(train_loader)
print(f"Data loaded. Train steps per epoch: {total_step}, Test size: {test_loader.size}")

# --- 5. 定义损失函数 ---
dice_loss_fn = DiceLoss().cuda()
criterion = torch.nn.CrossEntropyLoss() # 可以不带权重，因为Dice会处理不平衡

def iou_loss(pred, mask):
    pred = torch.sigmoid(pred)
    intersection = (pred * mask).sum(dim=(2, 3))
    union = (pred + mask).sum(dim=(2, 3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return 1 - iou.mean()

# --- 6. 全局训练状态变量 ---
writer = SummaryWriter(os.path.join(save_path, 'summary'))

# --- 7. 训练函数 ---
def train(train_loader, model, optimizer, epoch, save_path, current_step):
    model.train()
    loss_all = 0.0   
     # 定义组合损失的权重，可以作为超参数调整
    ce_weight = 1.0
    dice_weight = 1.0

    try:
        for i, (images, gts, depths) in enumerate(train_loader, start=1):
            optimizer.zero_grad()

            images, gts, depths = images.cuda(), gts.cuda(), depths.cuda()

            if gts.dim() == 4 and gts.shape[1] == 1:
                gts = gts.squeeze(1)
            gts = gts.long()

            predictions = model(images, depths) 
            s1, s2, s3, s4, s5 = predictions[0], predictions[1], predictions[2], predictions[3], predictions[4]

            loss_ce1 = criterion(s1, gts)
            loss_dice1 = dice_loss_fn(s1, gts)
            loss1 = loss_ce1 + loss_dice1 # 两者权重可以设为1:1，或调整

            loss_ce2 = criterion(s2, gts)
            loss_dice2 = dice_loss_fn(s2, gts)
            loss2 = loss_ce2 + loss_dice2
           
            loss_ce3 = criterion(s3, gts)
            loss_dice3 = dice_loss_fn(s3, gts)
            loss3 = ce_weight * loss_ce3 + dice_weight * loss_dice3

            loss_ce4 = criterion(s4, gts)
            loss_dice4 = dice_loss_fn(s4, gts)
            loss4 = ce_weight * loss_ce4 + dice_weight * loss_dice4

   
            loss_ce5 = criterion(s5, gts)
            loss_dice5 = dice_loss_fn(s5, gts)
            loss5 = ce_weight * loss_ce5 + dice_weight * loss_dice5

            total_loss = (1.0 * loss1 + 0.8 * loss2 + 0.6 * loss3 + 
                          0.4 * loss4 + 0.2 * loss5)
            total_loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            current_step += 1
            loss_all += total_loss.item()

            if i % 100 == 0 or i == len(train_loader) or i == 1:
                print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total Loss: {:.4f}'.
                      format(datetime.now(), epoch, opt.epoch, i, len(train_loader), total_loss.item()))
                writer.add_scalar('Loss/step_loss', total_loss.item(), global_step=current_step)

        avg_loss = loss_all / len(train_loader)
        logging.info(f'#TRAIN#: Epoch [{epoch:03d}/{opt.epoch:03d}], Average Loss: {avg_loss:.4f}')
        writer.add_scalar('Loss/epoch_avg_loss', avg_loss, global_step=epoch)

        if epoch % 50 == 0:
            torch.save(model.state_dict(), os.path.join(save_path, f'epoch_{epoch}.pth'))

    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        torch.save(model.state_dict(), os.path.join(save_path, f'interrupted_epoch_{epoch}.pth'))
        print('save checkpoints successfully!')
        raise

    return current_step

# --- 8. 测试函数 ---
results_csv_path = os.path.join(save_path, 'eval_results.csv')
def test(test_loader, model, epoch, save_path, tracker):
    model.eval()
    
    total_iou_per_class = np.zeros(NUM_CLASSES)
    total_fmeasure_per_class = np.zeros(NUM_CLASSES)
    # 记录每个类别在测试集中出现的次数，用于正确计算平均值
    class_occurrence = np.zeros(NUM_CLASSES)
    
    class_names = ['Background', 'Tomato']

    with torch.no_grad():
        for i in range(test_loader.size):
            image, gt, depth, name, img_for_post = test_loader.load_data()
            gt_numpy = np.asarray(gt, np.int64)
            if gt_numpy.max() > 1:
                gt_numpy = gt_numpy / 255
                
            if gt_numpy.ndim == 3:
                gt_numpy = gt_numpy.squeeze()

            image, depth = image.cuda(), depth.cuda()
            # res_logits, _, _, _, _ = model(image, depth)
            predictions, attention_maps = model(image, depth)
            res_logits = predictions[0]
            res_logits = F.interpolate(res_logits, size=gt_numpy.shape, mode='bilinear', align_corners=False)
            pred_map = torch.argmax(res_logits, dim=1).squeeze().cpu().numpy().astype(np.int64)

            # --- 1. 计算 mIoU ---
            c_, iou_per_class = detailed_cal_miou(pred_map, gt_numpy, num_classes=NUM_CLASSES)

             # --- 2. 逐类别计算 F-measure ---
            fmeasure_per_class_current_image = np.zeros(NUM_CLASSES)
            for c in range(NUM_CLASSES):
                pred_binary = (pred_map == c)
                gt_binary = (gt_numpy == c)
                
                # 只有当该类别在真值图中存在时，才计算指标并计入统计
                if np.sum(gt_binary) > 0:
                    class_occurrence[c] += 1
                    # 累加IoU
                    # 如果iou_per_class[c]是nan，加0；否则加其值
                    total_iou_per_class[c] += np.nan_to_num(iou_per_class[c])
                    # 计算并累加F-measure
                    total_fmeasure_per_class[c] += cal_fmeasure(pred_binary, gt_binary)
    
    # --- 循环结束后，计算并打印最终的详细报告 ---
    print("\n" + "="*40)
    print(f" detailed evaluation report at epoch: {epoch} ".upper().center(40, "="))
    print("="*40)
    
    # 计算每个类别的平均指标
    avg_iou_per_class = total_iou_per_class / (class_occurrence + 1e-6)
    avg_fmeasure_per_class = total_fmeasure_per_class / (class_occurrence + 1e-6)
    
    # 计算平均指标 (mIoU, mF)
    mIoU_avg = np.mean(avg_iou_per_class[class_occurrence > 0]) # 只对出现过的类别求平均
    mF_avg = np.mean(avg_fmeasure_per_class[class_occurrence > 0])
    
    # 打印表格
    print(f"{'Class':<15} | {'IoU':<10} | {'F-measure':<10}")
    print("-"*40)
    for c in range(NUM_CLASSES):
        if class_occurrence[c] > 0:
            print(f"{class_names[c]:<15} | {avg_iou_per_class[c]:<10.4f} | {avg_fmeasure_per_class[c]:<10.4f}")
    print("-"*40)
    print(f"{'Mean':<15} | {mIoU_avg:<10.4f} | {mF_avg:<10.4f}")
    print("="*40 + "\n")

    # --- 日志和模型保存逻辑 (使用前景类别的指标作为标准) ---
    # 我们只关心番茄（类别1）的性能
    tomato_iou = avg_iou_per_class[1]
    tomato_f = avg_fmeasure_per_class[1]
    
    log_msg = f'#TEST#: Epoch:{epoch}, Mean IoU:{mIoU_avg:.4f}, Tomato IoU:{tomato_iou:.4f}, Tomato F-measure:{tomato_f:.4f}'
    logging.info(log_msg)

    # --- 关键修改：返回一个包含所有重要指标的字典 ---
    results = {
        'epoch': epoch,
        'mIoU': mIoU_avg,
        'F-measure': mF_avg,
        'Tomato_IoU': tomato_iou,
        'Tomato_F': tomato_f
    }

    # 以关键类别（番茄）的IoU作为保存最佳模型的标准
    if tomato_iou > tracker['best_tomato_iou']:
        tracker['best_tomato_iou'] = tomato_iou
        tracker['best_epoch'] = epoch
        torch.save(model.state_dict(), os.path.join(save_path, 'epoch_best.pth'))
        best_log = f'>>> New best model saved at epoch {epoch} with Tomato IoU: {tracker["best_tomato_iou"]:.4f} <<<'
        print(best_log)
        logging.info(best_log)
    

    logging.info(f"#### Current best Tomato IoU: {tracker['best_tomato_iou']:.4f} at epoch {tracker['best_epoch']} ####")
    return tracker, results 


# --- 9. 主训练循环 ---
if __name__ == '__main__':
    print("="*40)
    print("Model GFLOPs and Params (optional):")
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input_rgb = torch.randn(1, 3, opt.trainsize, opt.trainsize).cuda()
        dummy_input_depth = torch.randn(1, 1, opt.trainsize, opt.trainsize).cuda()
        model.eval()
        with torch.no_grad():
            flops = FlopCountAnalysis(model, (dummy_input_rgb, dummy_input_depth))
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  - GFLOPs: {flops.total() / 1e9:.2f}G")
            print(f"  - Trainable Params: {params / 1e6:.2f}M")
    except Exception as e:
        print(f"  - Could not calculate FLOPs: {e}")
    print("="*40)

    print("Start training...")

    # --- 初始化CSV文件 ---
    results_csv_path = os.path.join(save_path, 'eval_results.csv')
    try:
        with open(results_csv_path, 'w', newline='') as csvfile:
            # --- 关键修改：使用新的变量名 csv_writer ---
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(['epoch', 'mIoU', 'F-measure', 'Tomato_IoU', 'Tomato_F'])
            # ----------------------------------------
        print(f"结果将记录在: {results_csv_path}")
    except IOError as e:
        print(f"错误：无法写入CSV文件: {e}")
    
    # --- 初始化训练状态变量 ---
    step = 0
    best_tracker = {'best_tomato_iou': 0.0, 'best_epoch': 0}
    EVAL_FREQ = 5    

    # --- 训练循环 ---
    for epoch in range(1, opt.epoch + 1):
        cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        # --- 这里的 writer 现在是正确的 SummaryWriter 对象 ---
        writer.add_scalar('learning_rate', cur_lr, global_step=epoch)

        try:
            step = train(train_loader, model, optimizer, epoch, save_path, step)
            
            if epoch % EVAL_FREQ == 0 or epoch == opt.epoch:
                best_tracker, epoch_results = test(test_loader, model, epoch, save_path, best_tracker)
                
                # --- 将测试结果写入CSV文件 ---
                try:
                    with open(results_csv_path, 'a', newline='') as csvfile:
                        # --- 关键修改：同样使用新的变量名 csv_writer ---
                        csv_writer = csv.writer(csvfile)
                        csv_writer.writerow([
                            epoch_results['epoch'],
                            epoch_results['mIoU'],
                            epoch_results['F-measure'],
                            epoch_results['Tomato_IoU'],
                            epoch_results['Tomato_F']
                        ])
                        # ---------------------------------------------
                except IOError as e:
                    print(f"错误：无法向CSV文件追加数据: {e}")

        except KeyboardInterrupt:
            print("\nTraining interrupted by user. Saving final model...")
            torch.save(model.state_dict(), os.path.join(save_path, 'interrupted.pth'))
            print("Model saved. Exiting.")
            sys.exit(0)

    # --- 这里的 writer 也是正确的 SummaryWriter 对象 ---
    writer.close()
    print("Training finished.")
