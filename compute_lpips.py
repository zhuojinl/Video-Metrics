import os
import fire
from tqdm import tqdm
import numpy as np
import torch
import math
from dataset_utils import process_nuscenes, process_gen_video
import lpips  # pip install lpips

# ignore torchvision UserWarning of 'weights'
import warnings
warnings.filterwarnings("ignore")

spatial = True         # Return a spatial map of perceptual distance.

# Linearly calibrated models (LPIPS)
loss_fn = lpips.LPIPS(net='alex', spatial=spatial) # Can also set net = 'squeeze' or 'vgg'
# loss_fn = lpips.LPIPS(net='alex', spatial=spatial, lpips=False) # Can also set net = 'squeeze' or 'vgg'

def trans(x):
    # if greyscale images add channel
    if x.shape[-3] == 1:
        x = x.repeat(1, 1, 3, 1, 1)

    # value range [0, 1] -> [-1, 1]
    x = x * 2 - 1

    return x

def eval_lpips(dataset1, dataset2, out_dir):
    batch_size = 50
    num_workers = 4
    device = "cuda"

    dataloader1 = torch.utils.data.DataLoader(dataset1,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             drop_last=False,
                                             num_workers=num_workers)

    dataloader2 = torch.utils.data.DataLoader(dataset2,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             drop_last=False,
                                             num_workers=num_workers)

    loss_fn.to(device)

    lpips_list = []  # results

    assert len(dataloader1) == len(dataloader2)
    first_batch = True
    for batch1, batch2 in tqdm(zip(dataloader1, dataloader2), ncols=80):
        if first_batch:
            print(f"size of batch: {batch1.shape}")
            first_batch = False

        batch1 = batch1.to(device)
        batch2 = batch2.to(device)

        B, T, _, _, _ = batch1.shape
        for b in range(B):
            for t in range(T):
                img1 = batch1[b, t].unsqueeze(0)  # shape (C, H, W), torch tensor
                img2 = batch2[b, t].unsqueeze(0)

                lpips = loss_fn.forward(img1, img2).mean().detach().cpu().tolist()
                lpips_list.append(lpips)

    lpips_array = np.array(lpips_list)  # Shape: (num_frames,)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "lpips.npy"), lpips_array)

    print(f"lpips mean: {np.mean(lpips_array)}")
    print(f"lpips std: {np.std(lpips_array)}")


def main(
    data_info="data/nuscenes_mmdet3d-12Hz/nuscenes_interp_12Hz_infos_track2_eval.pkl",
    vid_root="magicdrive-t-log/submission/video",
    out_dir="magicdrive-t-log/evaluation/lpips",
):
    if os.path.exists(os.path.join(out_dir, "lpips.npy")):
        print('Warning: skip evaluation by using existing lpips.npy')
        lpips_array = np.load(os.path.join(out_dir, "lpips.npy"))
        print(f"LPIPS mean: {np.mean(lpips_array)}")
        print(f"LPIPS std: {np.std(lpips_array)}")
        return

    dataset1 = process_nuscenes(data_info)
    dataset2 = process_gen_video(dataset1.scene_tokens, vid_root)
    eval_lpips(dataset1, dataset2, out_dir)

if __name__ == "__main__":
    fire.Fire(main)
