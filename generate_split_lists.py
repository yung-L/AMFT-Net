import argparse
from pathlib import Path

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate reproducible split lists from dataset roots.')
    parser.add_argument('--train_rgb_root', type=str, required=True)
    parser.add_argument('--test_rgb_root', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./splits')
    parser.add_argument('--val_rgb_root', type=str, default='')
    return parser.parse_args()


def list_relative_images(root):
    root = Path(root)
    items = []
    for path in root.rglob('*'):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            items.append(path.relative_to(root).as_posix())
    return sorted(items)


def write_list(items, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(item + '\n')


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    train_items = list_relative_images(args.train_rgb_root)
    test_items = list_relative_images(args.test_rgb_root)
    write_list(train_items, output_dir / 'train.txt')
    write_list(test_items, output_dir / 'test.txt')
    if args.val_rgb_root:
        val_items = list_relative_images(args.val_rgb_root)
        write_list(val_items, output_dir / 'val.txt')
    else:
        write_list([], output_dir / 'val.txt')
    print('train:', len(train_items))
    print('test:', len(test_items))
    print('split files written to:', output_dir)


if __name__ == '__main__':
    main()
