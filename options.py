import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--epoch', type=int, default=200, help='epoch number')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--batchsize', type=int, default=4, help='training batch size')
parser.add_argument('--trainsize', type=int, default=1024, help='training dataset size')
parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
parser.add_argument('--decay_epoch', type=int, default=60, help='every n epochs decay learning rate')
parser.add_argument('--load', type=str, default=None, help='train from checkpoints')
parser.add_argument('--gpu_id', type=str, default='0', help='train use gpu')


parser.add_argument('--rgb_root', type=str, default='/root/autodl-tmp/data_tom/RGBD_for_train/RGB/',
                    help='the training rgb images root')
parser.add_argument('--depth_root', type=str, default='/root/autodl-tmp/data_tom/RGBD_for_train/Depth/',
                    help='the training depth images root')
parser.add_argument('--gt_root', type=str, default='/root/autodl-tmp/data_tom/RGBD_for_train/GT/',
                    help='the training gt images root')

parser.add_argument('--test_rgb_root', type=str, default='/root/autodl-tmp/data_tom/test_in_train/RGB/',
                    help='the test rgb images root')
parser.add_argument('--test_depth_root', type=str, default='/root/autodl-tmp/data_tom/test_in_train/Depth/',
                    help='the test depth images root')
parser.add_argument('--test_gt_root', type=str, default='/root/autodl-tmp/data_tom/test_in_train/GT/',
                    help='the test gt images root')

parser.add_argument('--save_path', type=str, default='/root/autodl-tmp/output_new_3/', help='the path to save models and logs')

parser.add_argument('--exp_name', type=str, default='AMFT_Net_main', help='experiment name for logging and saving')
parser.add_argument("--num_classes", type=int, default=2, help="分割的类别数量") 

parser.add_argument('--pre', type=str, default=None,help='pre')
parser.add_argument('--cfg', type=str, default='/root/AMFT/models/VMamba/vmambav2v_tiny_224.yaml', help='cfg')
parser.add_argument("--opts", help="Modify config options by adding 'KEY VALUE' pairs.", default=None, nargs='+',)
opt = parser.parse_args()
