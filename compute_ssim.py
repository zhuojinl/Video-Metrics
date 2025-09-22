import os
import fire
from tqdm import tqdm
import numpy as np
import torch
import math
from dataset_utils import process_nuscenes, process_gen_video
import cv2  # opencv-python


def ssim(img1, img2):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim_function(img1, img2):
    # [0,1]
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[0] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[i], img2[i]))
            return np.array(ssims).mean()
        elif img1.shape[0] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def trans(x):
    return x

def eval_ssim(dataset1, dataset2, out_dir):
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

    ssim_list = []  # results

    assert len(dataloader1) == len(dataloader2)
    first_batch = True
    for batch1, batch2 in tqdm(zip(dataloader1, dataloader2), ncols=80):
        if first_batch:
            print(f"size of batch: {batch1.shape}")
            first_batch = False

        batch1 = batch1.cpu().numpy()
        batch2 = batch2.cpu().numpy()
        B, T, _, _, _ = batch1.shape
        for b in range(B):
            for t in range(T):
                img1 = batch1[b, t]
                img2 = batch2[b, t]
                ssim = calculate_ssim_function(img1, img2)
                ssim_list.append(ssim)

    ssim_array = np.array(ssim_list)  # Shape: (num_frames,)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "ssim.npy"), ssim_array)

    print(f"ssim mean: {np.mean(ssim_array)}")
    print(f"ssim std: {np.std(ssim_array)}")


def main(
    data_info="data/nuscenes_mmdet3d-12Hz/nuscenes_interp_12Hz_infos_track2_eval.pkl",
    vid_root="magicdrive-t-log/submission/video",
    out_dir="magicdrive-t-log/evaluation/ssim",
):
    if os.path.exists(os.path.join(out_dir, "ssim.npy")):
        print('Warning: skip evaluation by using existing ssim.npy')
        ssim_array = np.load(os.path.join(out_dir, "ssim.npy"))
        print(f"SSIM mean: {np.mean(ssim_array)}")
        print(f"SSIM std: {np.std(ssim_array)}")
        return

    dataset1 = process_nuscenes(data_info)
    dataset2 = process_gen_video(dataset1.scene_tokens, vid_root)
    eval_ssim(dataset1, dataset2, out_dir)

if __name__ == "__main__":
    fire.Fire(main)
