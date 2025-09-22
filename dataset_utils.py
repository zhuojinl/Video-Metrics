import mmcv
import os
from glob import glob
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as TF
from moviepy.editor import VideoFileClip


class ImgPathDataset(torch.utils.data.Dataset):
    def __init__(self, listoflist, scene_tokens, transform) -> None:
        self.data_list = listoflist
        self.scene_tokens = scene_tokens
        self.transform = transform

    def __getitem__(self, idx):
        li = self.data_list[idx]
        imgs = []
        for img in li:
            img = Image.open(img).convert('RGB')
            img = self.transform(img)
            imgs.append(img)
        imgs = torch.stack(imgs, dim=0)
        return imgs

    def __len__(self):
        return len(self.data_list)

class VidPathDataset(torch.utils.data.Dataset):
    def __init__(self, listoflist, scene_tokens, transform) -> None:
        token_video_map = {
            os.path.basename(path): path for path in listoflist
        }
        VIEW_ORDER = [
            "CAM_FRONT_LEFT",
            "CAM_FRONT",
            "CAM_FRONT_RIGHT",
            "CAM_BACK_RIGHT",
            "CAM_BACK",
            "CAM_BACK_LEFT",
        ]
        file_list = [token[0] + f"_{view}.mp4" for view in VIEW_ORDER for token in scene_tokens]
        self.data_list = [token_video_map[file] for file in file_list]
        self.transform = transform

    def __getitem__(self, idx):
        li = self.data_list[idx]
        clip = VideoFileClip(li)
        frames = clip.iter_frames()
        imgs = []
        for idx, frame in enumerate(frames):
            img = Image.fromarray(frame).convert('RGB')
            img = self.transform(img)
            imgs.append(img)
        imgs = torch.stack(imgs, dim=0)
        return imgs

    def __len__(self):
        return len(self.data_list)

def top_center_crop(img, target_size):
    fH, fW = target_size  # see mmdet3d, this is inversed
    newW, newH = img.size
    crop_h = newH - fH
    crop_w = int(max(0, newW - fW) / 2)
    crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
    img = img.crop(crop)
    return img

VIEW_ORDER = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
]

def get_clips(data_info):
    data = mmcv.load(data_info)
    scene_tokens = data['scene_tokens']
    token_info_dict = {}
    for info in data['infos']:
        token_info_dict[info['token']] = info
    clip_list = []
    for view in VIEW_ORDER:
        for tokens in scene_tokens:
            clip = []
            for token in tokens:
                clip.append(token_info_dict[token]['cams'][view]['data_path'])
            clip_list.append(clip)
    return clip_list, scene_tokens


def process_nuscenes(
    data_info="data/nuscenes_mmdet3d-12Hz/nuscenes_interp_12Hz_infos_track2_eval.pkl",
):
    IN_SIZE = (900, 1600)
    # TARGET_SIZE = (224, 400)
    TARGET_SIZE = (212, 400)
    resize_ratio = 0.25

    # original data
    _size = (int(IN_SIZE[0] * resize_ratio), int(IN_SIZE[1] * resize_ratio))  # size of (225, 400)
    transforms = TF.Compose([
        TF.Resize(_size, interpolation=TF.InterpolationMode.BICUBIC),  # resize into (225, 400)
        lambda x: top_center_crop(x, target_size=TARGET_SIZE),  # cropped from top-center (224, 400)
        TF.ToTensor(),
    ])
    clip_list, scene_tokens = get_clips(data_info)
    dataset = ImgPathDataset(clip_list, scene_tokens, transforms)
    return dataset

def process_gen_video(
    scene_tokens,
    vid_root="magicdrive-t-log/submission/video",
):
    IN_SIZE = (900, 1600)  # TODO (Zhuojin): Update for MagicDrive
    # TARGET_SIZE = (224, 400)
    TARGET_SIZE = (212, 400)
    resize_ratio = 0.25

    clip_list = glob(os.path.join(vid_root, "*/*.mp4"))
    print(f"I got {len(clip_list)} videos.")

    _size = (int(IN_SIZE[0] * resize_ratio), int(IN_SIZE[1] * resize_ratio))
    transforms = TF.Compose([
        TF.Resize(_size, interpolation=TF.InterpolationMode.BICUBIC),
        lambda x: top_center_crop(x, target_size=TARGET_SIZE),
        TF.ToTensor(),
    ])
    dataset = VidPathDataset(clip_list, scene_tokens, transforms)
    return dataset
