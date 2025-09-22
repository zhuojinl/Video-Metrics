import os
import fire
from tqdm import tqdm
import numpy as np
import torch
from dataset_utils import process_nuscenes, process_gen_video

def trans(x):
    # if greyscale images add channel
    if x.shape[-3] == 1:
        x = x.repeat(1, 1, 3, 1, 1)

    # permute BTCHW -> BCTHW
    x = x.permute(0, 2, 1, 3, 4)
    return x

def eval_fvd(dataset1, dataset2, out_dir, method='videogpt', load_from="../pretrained/fvd/videogpt"):
    dims = 400  # I3D (Kinetics-400 produces 400-dim feature vector)
    batch_size = 50
    num_workers = 4
    device = "cuda"
    # method = "videogpt"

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

    if method == 'styleganv':
        from fvd.styleganv.fvd import get_fvd_feats, frechet_distance, load_i3d_pretrained
    elif method == 'videogpt':
        from fvd.videogpt.fvd import load_i3d_pretrained
        from fvd.videogpt.fvd import get_fvd_logits as get_fvd_feats
        from fvd.videogpt.fvd import frechet_distance
    i3d = load_i3d_pretrained(device=device, load_from=load_from)  # Load i3d model

    assert len(dataloader1) == len(dataloader2)
    pred_arr1 = np.empty((len(dataset1), dims))
    pred_arr2 = np.empty((len(dataset2), dims))
    start_idx = 0
    first_batch = True
    for batch1, batch2 in tqdm(zip(dataloader1, dataloader2), ncols=80):
        if first_batch:
            print(f"size of batch: {batch1.shape}")
            first_batch = False

        with torch.no_grad():
            batch1 = trans(batch1)
            feats1 = get_fvd_feats(batch1, i3d=i3d, device=device)  # Compute fvd
            batch2 = trans(batch2)
            feats2 = get_fvd_feats(batch2, i3d=i3d, device=device)  # Compute fvd

        pred1 = feats1.cpu().numpy()
        pred2 = feats2.cpu().numpy()

        pred_arr1[start_idx:start_idx + pred1.shape[0]] = pred1
        pred_arr2[start_idx:start_idx + pred2.shape[0]] = pred2

        start_idx = start_idx + pred1.shape[0]  # Add batch size

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "fvd_feats_ori.npy"), pred_arr1)
    np.save(os.path.join(out_dir, "fvd_feats_gen.npy"), pred_arr2)

    if method == 'styleganv':
        from fvd.styleganv.fvd import frechet_distance
    elif method == 'videogpt':
        from fvd.videogpt.fvd import frechet_distance

    fvd = frechet_distance(torch.from_numpy(pred_arr1), torch.from_numpy(pred_arr2))
    print(f"FVD score: {fvd}")


def main(
    data_info="data/nuscenes_mmdet3d-12Hz/nuscenes_interp_12Hz_infos_track2_eval.pkl",
    vid_root="magicdrive-t-log/submission/video",
    method='videogpt',
    load_from="pretrained/fvd/videogpt",
    out_dir="magicdrive-t-log/evaluation/fvd",
):
    if os.path.exists(os.path.join(out_dir, "fvd_feats_ori.npy")) and os.path.exists(os.path.join(out_dir, "fvd_feats_gen.npy")):
        print('Warning: skip evaluation by using existing fvd_feats_ori.npy and fvd_feats_gen.npy')
        d1 = np.load(os.path.join(out_dir, "fvd_feats_ori.npy"))
        d2 = np.load(os.path.join(out_dir, "fvd_feats_gen.npy"))

        if method == 'styleganv':
            from fvd.styleganv.fvd import frechet_distance
        elif method == 'videogpt':
            from fvd.videogpt.fvd import frechet_distance

        fvd = frechet_distance(torch.from_numpy(d1), torch.from_numpy(d2))
        print(f"FVD score: {fvd}")
        return

    dataset1 = process_nuscenes(data_info)
    dataset2 = process_gen_video(dataset1.scene_tokens, vid_root)
    eval_fvd(dataset1, dataset2, out_dir, method=method, load_from=load_from)

if __name__ == "__main__":
    fire.Fire(main)
