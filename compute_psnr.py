import os
import fire
from tqdm import tqdm
import numpy as np
import torch
import math
from dataset_utils import process_nuscenes, process_gen_video

def img_psnr(img1, img2):
    # [0,1]
    # compute mse
    # mse = np.mean((img1-img2)**2)
    mse = np.mean((img1 / 1.0 - img2 / 1.0) ** 2)
    # compute psnr
    if mse < 1e-10:
        return 100
    psnr = 20 * math.log10(1 / math.sqrt(mse))
    return psnr

def trans(x):  # No need for transformation
    return x

def eval_psnr(dataset1, dataset2, out_dir):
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

    psnr_list = []  # results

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
                psnr = img_psnr(img1, img2)
                psnr_list.append(psnr)

    psnr_array = np.array(psnr_list)  # Shape: (num_frames,)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "psnr.npy"), psnr_array)

    print(f"PSNR mean: {np.mean(psnr_array)}")
    print(f"PSNR std: {np.std(psnr_array)}")


def main(
    data_info="data/nuscenes_mmdet3d-12Hz/nuscenes_interp_12Hz_infos_track2_eval.pkl",
    vid_root="magicdrive-t-log/submission/video",
    out_dir="magicdrive-t-log/evaluation/psnr",
):
    if os.path.exists(os.path.join(out_dir, "psnr.npy")):
        print('Warning: skip evaluation by using existing psnr.npy')
        psnr_array = np.load(os.path.join(out_dir, "psnr.npy"))
        print(f"PSNR mean: {np.mean(psnr_array)}")
        print(f"PSNR std: {np.std(psnr_array)}")
        return

    dataset1 = process_nuscenes(data_info)
    dataset2 = process_gen_video(dataset1.scene_tokens, vid_root)
    eval_psnr(dataset1, dataset2, out_dir)

if __name__ == "__main__":
    fire.Fire(main)
