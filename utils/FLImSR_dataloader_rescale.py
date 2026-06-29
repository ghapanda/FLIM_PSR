from PIL import Image
from mpi4py import MPI
import numpy as np
import os, glob
import torch
from torch.utils.data import DataLoader, Dataset
import random
import re
import numpy as np
import h5py
import torch
from tqdm import tqdm
import scipy.io as sio
def augment_img(img, mode):
    # img shape: (C, H, W)
    if mode == 0:
        return img
    elif mode == 1:
        return np.array([np.flipud(np.rot90(c)) for c in img])
    elif mode == 2:
        return np.array([np.flipud(c) for c in img])
    elif mode == 3:
        return np.array([np.rot90(c, k=3) for c in img])
    elif mode == 4:
        return np.array([np.flipud(np.rot90(c, k=2)) for c in img])
    elif mode == 5:
        return np.array([np.rot90(c) for c in img])
    elif mode == 6:
        return np.array([np.rot90(c, k=2) for c in img])
    elif mode == 7:
        return np.array([np.flipud(np.rot90(c, k=3)) for c in img])

def augment_img_torch(img, mode):
    # img: Tensor [C, H, W] on GPU
    assert isinstance(img, torch.Tensor), "Input must be a PyTorch tensor"
    assert img.ndim == 3, "Expected shape (C, H, W)"
    
    if mode == 0:
        return img
    elif mode == 1:
        return torch.rot90(torch.flip(img, dims=[1]), k=1, dims=[1, 2])
    elif mode == 2:
        return torch.flip(img, dims=[1])
    elif mode == 3:
        return torch.rot90(img, k=3, dims=[1, 2])
    elif mode == 4:
        return torch.rot90(torch.flip(img, dims=[1]), k=2, dims=[1, 2])
    elif mode == 5:
        return torch.rot90(img, k=1, dims=[1, 2])
    elif mode == 6:
        return torch.rot90(img, k=2, dims=[1, 2])
    elif mode == 7:
        return torch.rot90(torch.flip(img, dims=[1]), k=3, dims=[1, 2])
    else:
        raise ValueError(f"Invalid mode {mode}")

def augment_img_batch(imgs):
    # imgs: (B, C, H, W)
    assert imgs.ndim == 4, "Expected shape (B, C, H, W)"
    return torch.stack([augment_img_torch(img, random.randint(0, 7)) for img in imgs], dim=0)


class PairedMATDataset(Dataset):
    def __init__(self,low_patch_size,input_images, target_images, shard=0, num_shards=1,use_lifetime = True, use_intensity=False,scale=2,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True,background_thresh=0.1,num_tries=20,mask_dir=None):
        super().__init__()
        self.normalize=normalize
        self.clip=clip
        self.low_patch_size=low_patch_size
        self.scale=scale
        self.high_patch_size=self.low_patch_size*scale
        self.input_images = input_images[shard:][::num_shards]
        self.target_images = target_images[shard:][::num_shards]
        self.mask_dir = mask_dir
        self.input_fnames = [os.path.basename(fp) for fp in self.input_images]
        self.target_fnames = [os.path.basename(fp) for fp in self.target_images]
        self.common_fnames = self.input_fnames
        self.use_intensity=use_intensity
        self.use_lifetime=use_lifetime
        self.channels=channels
        self.max_vals = max_vals
        self.background_thresh = background_thresh
        self.num_tries = num_tries
        self.sample_names=[]
        for fname in self.common_fnames:
            match=re.match(r"Image_(.+?)_Ch\d+\.mat",fname)
            if match:
                self.sample_names.append(match.group(1))
        self.sample_names=list(set(self.sample_names))
        self.input_cache = {}
        self.target_cache = {}
        self.preloaded_slides=[]
        for sampleID in tqdm(self.sample_names, desc="Preloading .mat data into RAM"):
            in_channels = []
            tgt_channels = []

            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'Image_{sampleID}_Ch{ch}.mat'
                path = self.input_images[self.input_fnames.index(fname)]

                mat_data = self._load_input(path, ['LTImg', 'INTImg'] if self.use_intensity else ['LTImg'])
                if self.use_lifetime:
                    LTImg = mat_data['LTImg'].astype('float32')
                    if self.clip:
                        if self.max_vals:
                            p2=self.max_vals[self.channels.index(ch)]
                        else:
                            p2 = np.percentile(LTImg, 99.5)
                        LTImg = np.clip(LTImg, 0, p2)
                    if self.normalize:
                        LTImg = (LTImg - LTImg.min()) / (LTImg.max() - LTImg.min() + 1e-8)
                    in_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INTImg'].astype('float32')
                    if self.clip:
                        p2_intensity = np.percentile(INTImg, 99.5)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        INTImg = (INTImg - INTImg.min()) / (INTImg.max() - INTImg.min() + 1e-8)
                    in_channels.append(INTImg)

                # ---------- Load HR Target ----------
                try:
                    tname = f'Image_{sampleID}_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]
                except:
                    tname = f'Image_{sampleID}_01_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]

                mat_data = self._load_target(path, ['LTImg', 'INTImg'] if self.use_intensity else ['LTImg'])
                if self.use_lifetime:
                    LTImg = mat_data['LTImg'].astype('float32')
                    # mask = np.isnan(LTImg)
                    # LTImg_masked = LTImg[~mask]
                    if self.clip:
                        # LTImg_masked = np.clip(LTImg_masked, 0, p2)
                        if self.max_vals:
                            p2 = self.max_vals[self.channels.index(ch)]
                        else:
                            p2 = np.percentile(LTImg, 99.5)
                        LTImg = np.clip(LTImg, 0, p2)
                    if self.normalize:
                        # LTImg_masked = (LTImg_masked - LTImg_masked.min()) / (LTImg_masked.max() - LTImg_masked.min() + 1e-8)
                        LTImg = (LTImg - LTImg.min()) / (LTImg.max() - LTImg.min() + 1e-8)
                    # LTImg[~mask] = LTImg_masked
                    tgt_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INTImg'].astype('float32')
                    # mask = np.isnan(INTImg)
                    # INTImg_masked = INTImg[~mask]
                    if self.clip:
                        # INTImg_masked = np.clip(INTImg_masked, 0, p2_intensity)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        INTImg = (INTImg - INTImg.min()) / (INTImg.max() - INTImg.min() + 1e-8)
                    # INTImg[~mask] = INTImg_masked
                    tgt_channels.append(INTImg)

            lr_inp = np.stack(in_channels, axis=0)
            hr_tgt = np.stack(tgt_channels, axis=0)
            mask = Image.open(os.path.join(self.mask_dir, f"{sampleID}.png")).convert('L')
            mask = np.array(mask, dtype=np.float32) / 255.0  # Convert mask to float and normalize
            mask = mask.transpose((1, 0))  # Ensure mask is in the correct orientation

            self.preloaded_slides.append({
                'lr_inp': lr_inp,
                'hr_tgt': hr_tgt,
                'mask': mask,
                'sampleID': sampleID
            })
            print(f"Preloaded {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])
        
    def _get_worker_id(self):
        worker_info = torch.utils.data.get_worker_info()
        return worker_info.id if worker_info else 0

    def _load_input(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file {path} does not exist.")
        wid = self._get_worker_id()
        if wid not in self.input_cache:
            self.input_cache[wid] = {}
        if path not in self.input_cache[wid]:
            self.input_cache[wid][path] = h5py.File(path, 'r')
        f = self.input_cache[wid][path]
        return {k: f[k][()] for k in keys}

    def _load_target(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Target file {path} does not exist.")

        wid = self._get_worker_id()
        if wid not in self.target_cache:
            self.target_cache[wid] = {}
        if path not in self.target_cache[wid]:
            self.target_cache[wid][path] = h5py.File(path, 'r')
        f = self.target_cache[wid][path]

        return {k: f[k][()] for k in keys}



    def __len__(self):
        return len(self.preloaded_slides)

    def __getitem__(self, idx):
        lr_inp, hr_tgt,mask = self.preloaded_slides[idx]['lr_inp'], self.preloaded_slides[idx]['hr_tgt'], self.preloaded_slides[idx]['mask']
        assert mask.shape==hr_tgt.shape[-2:]

        # Compute allowed max crop origin for low-res image
        max_crop_y_lr = (hr_tgt.shape[1] - self.high_patch_size) // self.scale
        max_crop_x_lr = (hr_tgt.shape[2] - self.high_patch_size) // self.scale

        # Random crop origin in LR
        attempts = 0
        while attempts < self.num_tries:
            crop_y_lr = np.random.randint(0, max_crop_y_lr + 1)
            crop_x_lr = np.random.randint(0, max_crop_x_lr + 1)
                
            #high res top coordinates for cropping
            crop_y_hr = self.scale * crop_y_lr
            crop_x_hr = self.scale * crop_x_lr
                
            
            mask_cropped=mask[crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
            background=np.mean(mask_cropped)
            if background < self.background_thresh:   
                break
            attempts += 1


        hr_tgt_cropped = hr_tgt[:, crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
        lr_inp_cropped = lr_inp[:, crop_y_lr:crop_y_lr + self.low_patch_size, crop_x_lr:crop_x_lr + self.low_patch_size]

        mode = random.randint(0, 7)
        lr_inp, hr_tgt = augment_img(lr_inp_cropped, mode=mode), augment_img(hr_tgt_cropped, mode=mode)
        lr_inp = lr_inp.copy()
        hr_tgt = hr_tgt.copy()
        return lr_inp, hr_tgt
 
class PairedMATDataset_LC(Dataset):
    def __init__(self,high_patch_size,input_images, target_images, shard=0, num_shards=1,scale=2,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True,background_thresh=0.1,num_tries=20,mask_dir=None):
        super().__init__()
        self.normalize=normalize
        self.clip=clip
        self.scale=scale
        self.high_patch_size=high_patch_size
        self.input_images = input_images[shard:][::num_shards]
        self.target_images = target_images[shard:][::num_shards]
        self.mask_dir = mask_dir
        self.input_fnames = [os.path.basename(fp) for fp in self.input_images]
        self.target_fnames = [os.path.basename(fp) for fp in self.target_images]
        self.common_fnames = self.input_fnames
        self.channels=channels
        self.max_vals = max_vals
        self.background_thresh = background_thresh
        self.num_tries = num_tries
        self.sample_names=[]
        for fname in self.common_fnames:
            match=re.match(r"Image_(.+?)_Ch\d+\.mat",fname)
            if match:
                self.sample_names.append(match.group(1))
        self.sample_names=list(set(self.sample_names))
        self.input_cache = {}
        self.target_cache = {}
        self.preloaded_slides=[]
        for sampleID in tqdm(self.sample_names, desc="Preloading .mat data into RAM"):
            in_channels = []
            tgt_channels = []

            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'Image_{sampleID}_Ch{ch}.mat'
                path = self.input_images[self.input_fnames.index(fname)]

                mat_data = self._load_input(path, ['LCImg'])
                LCImg = mat_data['LCImg'].astype('float32')

                if self.clip:
                    if self.max_vals:
                        p2=self.max_vals[self.channels.index(ch)]
                    else:
                        p2 = np.quantile(LCImg,0.995 , axis=(1,2), keepdims=True)
                        p1 = np.quantile(LCImg,0.005 , axis=(1,2), keepdims=True)
                        LCImg = np.clip(LCImg, p1, p2)
                if self.normalize:
                    min_val = np.min(LCImg, axis=(1,2), keepdims=True)
                    max_val = np.max(LCImg, axis=(1,2), keepdims=True)
                    LCImg = (LCImg - min_val) / (max_val - min_val + 1e-8)
                in_channels.append(LCImg)

               

                # ---------- Load HR Target ----------
                try:
                    tname = f'Image_{sampleID}_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]
                except:
                    tname = f'Image_{sampleID}_01_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]

                mat_data = self._load_target(path, ['LCImg'])

                LCImg = mat_data['LCImg'].astype('float32')
                if self.clip:
                    if self.max_vals:
                        p2=self.max_vals[self.channels.index(ch)]
                    else:
                        LCImg = np.clip(LCImg, p1, p2)
                if self.normalize:
                    min_val = np.min(LCImg, axis=(1,2), keepdims=True)
                    max_val = np.max(LCImg, axis=(1,2), keepdims=True)
                    LCImg = (LCImg - min_val) / (max_val - min_val + 1e-8)
                tgt_channels.append(LCImg)

            lr_inp = np.stack(in_channels, axis=0)
            hr_tgt = np.stack(tgt_channels, axis=0)
            mask = Image.open(os.path.join(self.mask_dir, f"{sampleID}.png")).convert('L')
            mask = np.array(mask, dtype=np.float32) / 255.0  # Convert mask to float and normalize
            mask = mask.transpose((1, 0))  # Ensure mask is in the correct orientation

            self.preloaded_slides.append({
                'lr_inp': lr_inp,
                'hr_tgt': hr_tgt,
                'mask': mask,
                'sampleID': sampleID
            })
            print(f"Preloaded {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])
        
    def _get_worker_id(self):
        worker_info = torch.utils.data.get_worker_info()
        return worker_info.id if worker_info else 0

    def _load_input(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file {path} does not exist.")
        wid = self._get_worker_id()
        if wid not in self.input_cache:
            self.input_cache[wid] = {}
        if path not in self.input_cache[wid]:
            self.input_cache[wid][path] = h5py.File(path, 'r')
        f = self.input_cache[wid][path]
        return {k: f[k][()] for k in keys}

    def _load_target(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Target file {path} does not exist.")

        wid = self._get_worker_id()
        if wid not in self.target_cache:
            self.target_cache[wid] = {}
        if path not in self.target_cache[wid]:
            self.target_cache[wid][path] = h5py.File(path, 'r')
        f = self.target_cache[wid][path]

        return {k: f[k][()] for k in keys}



    def __len__(self):
        return len(self.preloaded_slides)

    def __getitem__(self, idx):
        lr_inp, hr_tgt,mask = self.preloaded_slides[idx]['lr_inp'], self.preloaded_slides[idx]['hr_tgt'], self.preloaded_slides[idx]['mask']
        assert mask.shape==hr_tgt.shape[-2:]
        if self.use_intensity:
            assert (lr_inp.shape[0] == len(self.channels) * 2 and hr_tgt.shape[0] == len(self.channels) * 2)
        else:
            assert (lr_inp.shape[0] == len(self.channels) and hr_tgt.shape[0] == len(self.channels))


        max_crop_y_hr = hr_tgt.shape[1] - self.high_patch_size
        max_crop_x_hr = hr_tgt.shape[2] - self.high_patch_size

        # Random crop origin in LR
        attempts = 0
        while attempts < self.num_tries:

            crop_y_hr = np.random.randint(0, max_crop_y_hr + 1)
            crop_x_hr = np.random.randint(0, max_crop_x_hr + 1)

            mask_cropped=mask[crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
            background=np.mean(mask_cropped)
            if background < self.background_thresh:   
                break
            attempts += 1


        hr_tgt_cropped = hr_tgt[:, crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
        lr_inp_cropped = lr_inp[:, crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]

        mode = random.randint(0, 7)
        lr_inp, hr_tgt = augment_img(lr_inp_cropped, mode=mode), augment_img(hr_tgt_cropped, mode=mode)
        lr_inp = lr_inp.copy()
        hr_tgt = hr_tgt.copy()
        return lr_inp, hr_tgt


        
    

class PairedMATDataset_test(Dataset):
    def __init__(self,high_patch_size,input_images, target_images,mask_dir=None, shard=0, num_shards=1,scale=2,use_intensity=False,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True):
        self.normalize=normalize
        self.clip=clip
        self.high_patch_size=high_patch_size
        self.scale=scale
        self.low_patch_size=self.high_patch_size//scale
        self.input_images = input_images[shard:][::num_shards]
        self.target_images = target_images[shard:][::num_shards]
        self.mask_dir = mask_dir
        self.input_fnames = [os.path.basename(fp) for fp in self.input_images]
        self.target_fnames = [os.path.basename(fp) for fp in self.target_images]
        self.common_fnames = self.input_fnames
        self.use_intensity=use_intensity
        self.channels=channels
        self.sample_names=[]
        self.max_vals = max_vals
        for fname in self.common_fnames:
            match=re.match(r"Image_(.+?)_Ch\d+\.mat",fname)
            if match:
                self.sample_names.append(match.group(1))
        self.sample_names=list(set(self.sample_names))
        self.input_cache = {}
        self.target_cache = {}
        self.preloaded_slides=[]
        for sampleID in tqdm(self.sample_names, desc="Preloading .mat data into RAM"):
            in_channels = []
            tgt_channels = []
            in_scales = []  # Store (min, max) for each input channel
            tgt_scales = []  # Store (min, max) for each target channel

            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'Image_{sampleID}_Ch{ch}.mat'
                path = self.input_images[self.input_fnames.index(fname)]

                mat_data = self._load_input(path, ['LTImg', 'INTImg'] if self.use_intensity else ['LTImg'])

                LTImg = mat_data['LTImg'].astype('float32')
                if self.clip:
                    if self.max_vals:
                        p2=self.max_vals[self.channels.index(ch)]
                    else:
                        p2 = np.percentile(LTImg, 99.5)
                    LTImg = np.clip(LTImg, 0, p2)
                if self.normalize:
                    min_val = LTImg.min()
                    max_val = LTImg.max()
                    LTImg = (LTImg - min_val) / (max_val - min_val + 1e-8)
                    in_scales.append((min_val, max_val))
                else:
                    in_scales.append((0.0, 1.0))
                in_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INTImg'].astype('float32')
                    if self.clip:
                        p2_intensity = np.percentile(INTImg, 99.5)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        min_val = INTImg.min()
                        max_val = INTImg.max()
                        INTImg = (INTImg - min_val) / (max_val - min_val + 1e-8)
                        in_scales.append((min_val, max_val))
                    else:
                        in_scales.append((0.0, 1.0))
                    in_channels.append(INTImg)

                # ---------- Load HR Target ----------
                try:
                    tname = f'Image_{sampleID}_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]
                except:
                    tname = f'Image_{sampleID}_01_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]

                mat_data = self._load_target(path, ['LTImg', 'INTImg'] if self.use_intensity else ['LTImg'])

                LTImg = mat_data['LTImg'].astype('float32')

                if self.clip:
                    if self.max_vals:
                        p2 = self.max_vals[self.channels.index(ch)]
                    else:
                        p2 = np.percentile(LTImg, 99.5)
                    LTImg = np.clip(LTImg, 0, p2)
                if self.normalize:
                    min_val = LTImg.min()
                    max_val = LTImg.max()
                    LTImg = (LTImg - min_val) / (max_val - min_val + 1e-8)
                    tgt_scales.append((min_val, max_val))
                else:
                    tgt_scales.append((0.0, 1.0))
                tgt_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INTImg'].astype('float32')
                    if self.clip:
                        p2_intensity = np.percentile(INTImg, 99.5)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        min_val = INTImg.min()
                        max_val = INTImg.max()
                        INTImg = (INTImg - min_val) / (max_val - min_val + 1e-8)
                        tgt_scales.append((min_val, max_val))
                    else:
                        tgt_scales.append((0.0, 1.0))
                    tgt_channels.append(INTImg)

            lr_inp = np.stack(in_channels, axis=0)
            hr_tgt = np.stack(tgt_channels, axis=0)
            mask= Image.open(os.path.join(self.mask_dir, f"{sampleID}.png")).convert('L')
            mask = np.array(mask, dtype=np.float32) / 255.0
            mask = mask.transpose((1, 0))  # Ensure mask is in the correct orientation

            self.preloaded_slides.append({
                'lr_inp': lr_inp,
                'hr_tgt': hr_tgt,
                'mask': mask,
                'sampleID': sampleID,
                'in_scales': in_scales,  # List of (min, max) for each input channel
                'tgt_scales': tgt_scales  # List of (min, max) for each target channel
            })
            print(f"Preloaded {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])
        # np.random.seed(42)  # Set a fixed seed for reproducibility
    def _get_worker_id(self):
        worker_info = torch.utils.data.get_worker_info()
        return worker_info.id if worker_info else 0

    def _load_input(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file {path} does not exist.")
        wid = self._get_worker_id()
        if wid not in self.input_cache:
            self.input_cache[wid] = {}
        if path not in self.input_cache[wid]:
            self.input_cache[wid][path] = h5py.File(path, 'r')
        f = self.input_cache[wid][path]
        return {k: f[k][()] for k in keys}

    def _load_target(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Target file {path} does not exist.")

        wid = self._get_worker_id()
        if wid not in self.target_cache:
            self.target_cache[wid] = {}
        if path not in self.target_cache[wid]:
            self.target_cache[wid][path] = h5py.File(path, 'r')
        f = self.target_cache[wid][path]
        return {k: f[k][()] for k in keys}
    
    def __len__(self):
        return len(self.sample_names)

    def __getitem__(self, idx):
        
        lr_inp = self.preloaded_slides[idx]['lr_inp']
        hr_tgt = self.preloaded_slides[idx]['hr_tgt']
        mask= self.preloaded_slides[idx]['mask']
        in_scales = self.preloaded_slides[idx]['in_scales']
        tgt_scales = self.preloaded_slides[idx]['tgt_scales']
        assert mask.shape==hr_tgt.shape[-2:]

        if self.use_intensity:
            assert (lr_inp.shape[0]==len(self.channels)*2 and hr_tgt.shape[0]==len(self.channels)*2)

        else:
            assert (lr_inp.shape[0]==len(self.channels) and hr_tgt.shape[0]==len(self.channels))
        print(f"Sample {self.preloaded_slides[idx]['sampleID']} ")

        # # Compute allowed max crop origin for low-res image
        # max_crop_y_lr = (hr_tgt.shape[1] - self.high_patch_size) // self.scale
        # max_crop_x_lr = (hr_tgt.shape[2] - self.high_patch_size) // self.scale

        # # Random crop origin in HR. seed already set
        # crop_y_lr = np.random.randint(max_crop_y_lr//5, max_crop_y_lr + 1)
        # crop_x_lr = np.random.randint(0, max_crop_x_lr + 1)
        # print(f"Crop origin in LR: ({crop_y_lr}, {crop_x_lr})")
        # #high res top  coordinates for cropping
        # crop_y_hr=self.scale*crop_y_lr
        # crop_x_hr=self.scale*crop_x_lr



        # Compute allowed max crop origin for low-res image
        max_crop_y_hr = (hr_tgt.shape[1] - self.high_patch_size) 
        max_crop_x_hr = (hr_tgt.shape[2] - self.high_patch_size) 

        # Random crop origin in HR. seed already set
        crop_y_hr = np.random.randint(0, max_crop_y_hr + 1)
        crop_x_hr = np.random.randint(0, max_crop_x_hr + 1)
        print(f"Crop origin in HR: ({crop_y_hr}, {crop_x_hr})")
        #high res top  coordinates for cropping
        crop_y_lr = crop_y_hr // self.scale
        crop_x_lr = crop_x_hr // self.scale

        lr_inp = lr_inp[:,crop_y_lr:crop_y_lr+self.low_patch_size,crop_x_lr:crop_x_lr+self.low_patch_size].copy()
        hr_tgt = hr_tgt[:,crop_y_hr:crop_y_hr+self.high_patch_size,crop_x_hr:crop_x_hr+self.high_patch_size].copy()
        mask = mask[crop_y_hr:crop_y_hr+self.high_patch_size,crop_x_hr:crop_x_hr+self.high_patch_size].copy()

        return lr_inp, hr_tgt, mask, in_scales, tgt_scales
    





  


def load_paired_mat_data(
    *, input_dir, target_dir, batch_size, image_size,  deterministic=False,scale=2,use_lifetime=True,
    use_intensity=False,
    channels=[1,2,4],
    max_vals=[6.5758,6.6100, 7.1870],
    normalize=True,clip=True
):

    if not input_dir:
        raise ValueError("unspecified data directory")
    all_inputs = glob.glob(os.path.join(input_dir, '*.mat')) #low resolution FLIm
    if not target_dir:
        raise ValueError("unspecified data directory")
    all_targets = glob.glob(os.path.join(target_dir, '*.mat')) #high resolution FLIm
    mask_dir= os.path.join(target_dir, "masks")

    dataset = PairedMATDataset(
        image_size,
        all_inputs,
        all_targets,
        mask_dir=mask_dir,
        shard=MPI.COMM_WORLD.Get_rank(),
        num_shards=MPI.COMM_WORLD.Get_size(),
        scale=scale,
        use_intensity=use_intensity,
        use_lifetime=use_lifetime,
        channels=channels,
        normalize=normalize,
        clip=clip,
        max_vals=max_vals
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True,pin_memory=True
            # ,prefetch_factor=4, persistent_workers=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True,pin_memory=True
            # ,prefetch_factor=4,persistent_workers=True
        )
    while True:
        yield from loader


def load_paired_mat_data_test(
    *, input_dir, target_dir, batch_size, image_size,  scale, deterministic=True,use_intensity=False,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True):

    if not input_dir:
        raise ValueError("unspecified data directory")
    all_inputs = glob.glob(os.path.join(input_dir, '*.mat'))
    if not target_dir:
        raise ValueError("unspecified data directory")
    all_targets = glob.glob(os.path.join(target_dir, '*.mat'))
    mask_dir= os.path.join(target_dir, "masks")

    dataset = PairedMATDataset_test(
        image_size,
        all_inputs,
        all_targets,
        mask_dir=mask_dir,
        shard=MPI.COMM_WORLD.Get_rank(),
        num_shards=MPI.COMM_WORLD.Get_size(),
        scale=scale,
        use_intensity=use_intensity,
        channels=channels,
        normalize=normalize,
        clip=clip,
        max_vals=max_vals
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True,pin_memory=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True,pin_memory=True
        )
    while True:
        yield from loader


class RoiDataset(Dataset):
    def __init__(self, lr_dir, hr_dir,image_size=256,use_lifetime=True,use_intensity=True,channels=[1,2,4],target_snr_db=None,normalize=True,clip=True,max_vals=[6.5758,6.6100, 7.1870],include_scales=False):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.channels = channels
        self.image_size = image_size
        self.use_intensity = use_intensity
        self.use_lifetime = use_lifetime
        self.channels = channels
        self.target_snr_db = target_snr_db
        self.normalize = normalize
        self.clip = clip
        self.max_vals = max_vals
        self.include_scales = include_scales
        files = glob.glob(os.path.join(lr_dir, '*.mat')) 
        pat = re.compile(r"roi_(\d+)_image_([A-Za-z0-9_]+)_ch\d+\.mat$", re.IGNORECASE)
        self.samples = []
        for f in files:
            m = pat.match(os.path.basename(f))
            if m:
                rid = str(int(m.group(1)))   #roi id      
                sample = m.group(2)      #sample name  
                if (rid, sample) not in  self.samples: 
                    self.samples.append((rid, sample)) 
        self.samples.sort()

        self.preloaded_slides = []
        self.input_cache = {}
        self.target_cache = {}

        for sampleID in tqdm(self.samples, desc="Preparing ROI dataset"):
            roi_id, sample_name = sampleID
            in_channels = []
            tgt_channels = []
            in_scales = []
            tgt_scales = []
            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.lr_dir, fname)

                mat_data = self._load_mat(path)
                if self.use_lifetime:
                    LTImg = mat_data['LT_crop'].astype('float32')
                    if self.clip:
                        if self.max_vals:
                            p2 = self.max_vals[self.channels.index(ch)]
                        else:
                            p2 = np.percentile(LTImg, 99.5)
                        LTImg = np.clip(LTImg, 0, p2)
                    if self.normalize:
                        min_val = LTImg.min()
                        max_val = LTImg.max()
                        LTImg = (LTImg - min_val) / (max_val - min_val + 1e-8)
                        in_scales.append((min_val, max_val))
                    else:
                        in_scales.append((0.0, 1.0))
                    in_channels.append(LTImg)
                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
                    if self.clip:
                        p2_intensity = np.percentile(INTImg, 99.5)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        min_val = INTImg.min()
                        max_val = INTImg.max()
                        INTImg = (INTImg - min_val) / (max_val - min_val + 1e-8)
                        in_scales.append((min_val, max_val))
                    else:
                        in_scales.append((0.0, 1.0))
                    in_channels.append(INTImg)

                # ---------- Load HR Target ----------
           
                tname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.hr_dir, tname)

                mat_data = self._load_mat(path)

                if self.use_lifetime:
                    LTImg = mat_data['LT_crop'].astype('float32')
                    if self.clip:
                        if self.max_vals:
                            p2 = self.max_vals[self.channels.index(ch)]
                        else:
                            p2 = np.percentile(LTImg, 99.5)
                        LTImg = np.clip(LTImg, 0, p2)
                    if self.normalize:
                        min_val = LTImg.min()
                        max_val = LTImg.max()
                        LTImg = (LTImg - min_val) / (max_val - min_val + 1e-8)
                        tgt_scales.append((min_val, max_val))
                    else:
                        tgt_scales.append((0.0, 1.0))
                    tgt_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
                    if self.clip:
                        p2_intensity = np.percentile(INTImg, 99.5)
                        INTImg = np.clip(INTImg, 0, p2_intensity)
                    if self.normalize:
                        min_val = INTImg.min()
                        max_val = INTImg.max()
                        INTImg = (INTImg - min_val) / (max_val - min_val + 1e-8)
                        tgt_scales.append((min_val, max_val))
                    else:
                        tgt_scales.append((0.0, 1.0))
                    tgt_channels.append(INTImg)
            lr_inp = np.stack(in_channels, axis=0)
            hr_tgt = np.stack(tgt_channels, axis=0)
            if self.target_snr_db is not None:
                lr_inp_noise = np.copy(lr_inp)
                for i in range(lr_inp.shape[0]):
                    s = np.quantile(lr_inp[i], 0.995)
                    b = np.quantile(lr_inp[i], 0.005)
                    sigma = 1/(10**(self.target_snr_db / 20)) * np.abs(s-b)
                    print(f"Adding noise to channel {i} with sigma={sigma:.4f} for target SNR of {self.target_snr_db} dB")
                    noise_pattern = np.random.normal(0, sigma, size=lr_inp[i].shape)
                    lr_inp_noise[i] += noise_pattern 
                    lr_inp_noise[i] = np.clip(lr_inp_noise[i], 0, 1)  # Ensure no negative values
                self.preloaded_slides.append({
                    'lr_inp': lr_inp,
                    'lr_inp_noise': lr_inp_noise,
                    'noise_pattern': noise_pattern,
                    'hr_tgt': hr_tgt,
                    'in_scales': in_scales,
                    'tgt_scales': tgt_scales,
                    'sampleID': sampleID
                })
            else:
                self.preloaded_slides.append({
                    'lr_inp': lr_inp,
                    'hr_tgt': hr_tgt,
                    'in_scales': in_scales,
                    'tgt_scales': tgt_scales,
                    'sampleID': sampleID
                })
            print(f"Preloaded ROI {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])


    def _load_mat(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"File {path} does not exist.")
        mat_data = sio.loadmat(path)
        return mat_data
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        lr_inp = self.preloaded_slides[idx]['lr_inp']
        hr_tgt = self.preloaded_slides[idx]['hr_tgt']
        in_scales = self.preloaded_slides[idx]['in_scales']
        tgt_scales = self.preloaded_slides[idx]['tgt_scales']
        if self.target_snr_db is not None:
            lr_inp_noise = self.preloaded_slides[idx]['lr_inp_noise']
            if self.include_scales:
                return lr_inp, hr_tgt, lr_inp_noise, in_scales, tgt_scales
            return lr_inp, hr_tgt, lr_inp_noise
        if self.include_scales:
            return lr_inp, hr_tgt, in_scales, tgt_scales
        return lr_inp, hr_tgt

def load_roi_data(lr_data_dir, hr_data_dir, batch_size, image_size,use_lifetime=True,use_intensity=True,channels=[1,2,4],target_snr_db = None,normalize=True,clip=True,max_vals=[6.5758,6.6100, 7.1870],include_scales=False):
    data = RoiDataset(
        lr_dir=lr_data_dir,
        hr_dir=hr_data_dir,
        image_size=image_size,
        use_lifetime=use_lifetime,
        use_intensity=use_intensity,
        channels=channels,
        target_snr_db=target_snr_db,
        normalize=normalize,
        clip=clip,
        max_vals=max_vals,
        include_scales=include_scales,
    )
  
    loader = DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False,pin_memory=True
    )
    while True:
        yield from loader


class PairedMATDataset_LC(Dataset):
    def __init__(self,low_patch_size,input_images, target_images, shard=0, num_shards=1,scale=2,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True,background_thresh=0.1,num_tries=20,mask_dir=None):
        super().__init__()
        self.normalize=normalize
        self.clip=clip
        self.scale=scale
        self.low_patch_size=low_patch_size
        self.high_patch_size=self.low_patch_size*scale
        self.input_images = input_images[shard:][::num_shards]
        self.target_images = target_images[shard:][::num_shards]
        self.mask_dir = mask_dir
        self.input_fnames = [os.path.basename(fp) for fp in self.input_images]
        self.target_fnames = [os.path.basename(fp) for fp in self.target_images]
        self.common_fnames = self.input_fnames
        self.channels=channels
        self.max_vals = max_vals
        self.background_thresh = background_thresh
        self.num_tries = num_tries
        self.sample_names=[]
        for fname in self.common_fnames:
            match=re.match(r"Image_(.+?)_Ch\d+\.mat",fname)
            if match:
                self.sample_names.append(match.group(1))
        self.sample_names=list(set(self.sample_names))
        self.input_cache = {}
        self.target_cache = {}
        self.preloaded_slides=[]
        for sampleID in tqdm(self.sample_names, desc="Preloading .mat data into RAM"):
            in_channels = []
            tgt_channels = []

            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'Image_{sampleID}_Ch{ch}.mat'
                path = self.input_images[self.input_fnames.index(fname)]

                mat_data = self._load_input(path, ['LCImg'])
                LCImg = mat_data['LCImg'].astype('float32')
                LCImg = LCImg.transpose(2,0,1)  # Change shape from (H, W, C) to (C, H, W)

                if self.clip:
                    if self.max_vals:
                        p2=self.max_vals[self.channels.index(ch)]
                    else:
                        p2 = np.quantile(LCImg,0.995 , axis=(1,2), keepdims=True)
                        p1 = np.quantile(LCImg,0.005 , axis=(1,2), keepdims=True)
                        LCImg = np.clip(LCImg, p1, p2)
                if self.normalize:
                    min_val = np.min(LCImg, axis=(1,2), keepdims=True)
                    max_val = np.max(LCImg, axis=(1,2), keepdims=True)
                    LCImg = (LCImg - min_val) / (max_val - min_val + 1e-8)
                in_channels.append(LCImg)

               

                # ---------- Load HR Target ----------
                try:
                    tname = f'Image_{sampleID}_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]
                except:
                    tname = f'Image_{sampleID}_01_Ch{ch}.mat'
                    path = self.target_images[self.target_fnames.index(tname)]

                mat_data = self._load_target(path, ['LCImg'])

                LCImg = mat_data['LCImg'].astype('float32')
                LCImg = LCImg.transpose(2,0,1)  # Change shape from (H, W, C) to (C, H, W)
                if self.clip:
                    if self.max_vals:
                        p2=self.max_vals[self.channels.index(ch)]
                    else:
                        p2 = np.quantile(LCImg,0.995 , axis=(1,2), keepdims=True)
                        p1 = np.quantile(LCImg,0.005 , axis=(1,2), keepdims=True)
                        LCImg = np.clip(LCImg, p1, p2)
                if self.normalize:
                    min_val = np.min(LCImg, axis=(1,2), keepdims=True)
                    max_val = np.max(LCImg, axis=(1,2), keepdims=True)
                    LCImg = (LCImg - min_val) / (max_val - min_val + 1e-8)
                tgt_channels.append(LCImg)

            lr_inp = np.stack(in_channels, axis=0)
            H, W = lr_inp.shape[-2:]
            lr_inp = np.ascontiguousarray(lr_inp).reshape(-1, H, W)
            hr_tgt = np.stack(tgt_channels, axis=0)
            H, W = hr_tgt.shape[-2:]
            hr_tgt = np.ascontiguousarray(hr_tgt).reshape(-1, H, W)
            mask = Image.open(os.path.join(self.mask_dir, f"{sampleID}.png")).convert('L')
            mask = np.array(mask, dtype=np.float32) / 255.0  # Convert mask to float and normalize
            mask = mask.transpose((1, 0))  # Ensure mask is in the correct orientation

            self.preloaded_slides.append({
                'lr_inp': lr_inp,
                'hr_tgt': hr_tgt,
                'mask': mask,
                'sampleID': sampleID
            })
            print(f"Preloaded {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])
        
    def _get_worker_id(self):
        worker_info = torch.utils.data.get_worker_info()
        return worker_info.id if worker_info else 0

    def _load_input(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file {path} does not exist.")
        wid = self._get_worker_id()
        if wid not in self.input_cache:
            self.input_cache[wid] = {}
        if path not in self.input_cache[wid]:
            self.input_cache[wid][path] = h5py.File(path, 'r')
        f = self.input_cache[wid][path]
        return {k: f[k][()] for k in keys}

    def _load_target(self, path, keys):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Target file {path} does not exist.")

        wid = self._get_worker_id()
        if wid not in self.target_cache:
            self.target_cache[wid] = {}
        if path not in self.target_cache[wid]:
            self.target_cache[wid][path] = h5py.File(path, 'r')
        f = self.target_cache[wid][path]

        return {k: f[k][()] for k in keys}



    def __len__(self):
        return len(self.preloaded_slides)

    def __getitem__(self, idx):
        lr_inp, hr_tgt,mask = self.preloaded_slides[idx]['lr_inp'], self.preloaded_slides[idx]['hr_tgt'], self.preloaded_slides[idx]['mask']
        assert mask.shape==hr_tgt.shape[-2:]
 
        assert (lr_inp.shape[0] == len(self.channels)*12 and hr_tgt.shape[0] == len(self.channels)*12)


        # Compute allowed max crop origin for low-res image
        max_crop_y_lr = (hr_tgt.shape[-2] - self.high_patch_size) // self.scale
        max_crop_x_lr = (hr_tgt.shape[-1] - self.high_patch_size) // self.scale

        # Random crop origin in LR
        attempts = 0
        while attempts < self.num_tries:
            crop_y_lr = np.random.randint(0, max_crop_y_lr + 1)
            crop_x_lr = np.random.randint(0, max_crop_x_lr + 1)
                
            #high res top coordinates for cropping
            crop_y_hr = self.scale * crop_y_lr
            crop_x_hr = self.scale * crop_x_lr
                
            
            mask_cropped=mask[crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
            background=np.mean(mask_cropped)
            if background < self.background_thresh:   
                break
            attempts += 1


        hr_tgt_cropped = hr_tgt[:, crop_y_hr:crop_y_hr + self.high_patch_size, crop_x_hr:crop_x_hr + self.high_patch_size]
        lr_inp_cropped = lr_inp[:, crop_y_lr:crop_y_lr + self.low_patch_size, crop_x_lr:crop_x_lr + self.low_patch_size]

        mode = random.randint(0, 7)
        lr_inp, hr_tgt = augment_img(lr_inp_cropped, mode=mode), augment_img(hr_tgt_cropped, mode=mode)
        lr_inp = lr_inp.copy().astype(np.float32)
        hr_tgt = hr_tgt.copy().astype(np.float32)
        return lr_inp, hr_tgt
def load_paired_mat_data_LC(
    *, input_dir, target_dir, batch_size, image_size,  deterministic=False,scale=2,channels=[1,2,4],max_vals=[6.5758,6.6100, 7.1870],normalize=True,clip=True
):
    """
    For a dataset, create a generator over (images, kwargs) pairs.

    Each images is an NCHW float tensor, and the kwargs dict contains zero or
    more keys, each of which map to a batched Tensor of their own.
    The kwargs dict can be used for class labels, in which case the key is "y"
    and the values are integer tensors of class labels.

    :param data_dir: a dataset directory.
    :param batch_size: the batch size of each returned pair.
    :param image_size: the size to which images are resized.
    :param class_cond: if True, include a "y" key in returned dicts for class
                       label. If classes are not available and this is true, an
                       exception will be raised.
    :param deterministic: if True, yield results in a deterministic order.
    """
    if not input_dir:
        raise ValueError("unspecified data directory")
    all_inputs = glob.glob(os.path.join(input_dir, '*.mat')) #low resolution FLIm
    if not target_dir:
        raise ValueError("unspecified data directory")
    all_targets = glob.glob(os.path.join(target_dir, '*.mat')) #high resolution FLIm
    mask_dir= os.path.join(target_dir, "masks")
    dataset = PairedMATDataset_LC(
        image_size,
        all_inputs,
        all_targets,
        mask_dir=mask_dir,
        shard=MPI.COMM_WORLD.Get_rank(),
        num_shards=MPI.COMM_WORLD.Get_size(),
        scale=scale,
        channels=channels,
        normalize=normalize,
        clip=clip,
        max_vals=max_vals
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True,pin_memory=True
            # ,prefetch_factor=4, persistent_workers=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True,pin_memory=True
            # ,prefetch_factor=4,persistent_workers=True
        )
    while True:
        yield from loader
class RoiDataset_LC(Dataset):
    def __init__(self, lr_dir, hr_dir,image_size=256,use_intensity=True,channels=[1,2,4]):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.channels = channels
        self.image_size = image_size
        self.use_intensity = use_intensity
        self.channels = channels
        files = glob.glob(os.path.join(lr_dir, '*.mat')) 
        pat = re.compile(r"roi_(\d+)_image_([A-Za-z0-9_]+)_ch\d+\.mat$", re.IGNORECASE)
        self.samples = []
        for f in files:
            m = pat.match(os.path.basename(f))
            if m:
                rid = str(int(m.group(1)))   #roi id      
                sample = m.group(2)      #sample name  
                if (rid, sample) not in  self.samples: 
                    self.samples.append((rid, sample)) 
        self.samples.sort()

        self.preloaded_slides = []
        self.input_cache = {}
        self.target_cache = {}

        for sampleID in tqdm(self.samples, desc="Preparing ROI dataset"):
            roi_id, sample_name = sampleID
            LC_in_channels = []
            LT_in_channels = []
            INT_in_channels = []
            LT_tgt_channels = []
            INT_tgt_channels = []
            LC_tgt_channels = []
            min_max_LC_vals = []
            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.lr_dir, fname)
                mat_data = self._load_mat(path)

                LTImg = mat_data['LT_crop'].astype('float32')
                LCImg = mat_data['LC_crop'].astype('float32')
                min_max_LC_vals.append((mat_data['min_lc'].astype('float32'), mat_data['max_lc'].astype('float32')))
                LT_in_channels.append(LTImg)
                LC_in_channels.append(LCImg)
                
                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
                    INT_in_channels.append(INTImg)

                # ---------- Load HR Target ----------
           
                tname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.hr_dir, tname)
                mat_data = self._load_mat(path)

                LTImg = mat_data['LT_crop'].astype('float32')
                LCImg = mat_data['LC_crop'].astype('float32')
                LT_tgt_channels.append(LTImg)  
                LC_tgt_channels.append(LCImg)

                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
                    INT_tgt_channels.append(INTImg)
            lr_inp = np.concatenate(LC_in_channels, axis=0)
            hr_tgt = np.concatenate(LC_tgt_channels, axis=0)
            self.preloaded_slides.append({
                'lr_inp': lr_inp,
                'hr_tgt': hr_tgt,
                'min_max_LC_vals': min_max_LC_vals,
                'INT_lr': np.stack(INT_in_channels, axis=0) if self.use_intensity else None,
                'LT_lr': np.stack(LT_in_channels, axis=0),
                'INT_hr': np.stack(INT_tgt_channels, axis=0) if self.use_intensity else None,
                'LT_hr': np.stack(LT_tgt_channels, axis=0),
                'sampleID': sampleID
            })
            print(f"Preloaded ROI {sampleID} with shape {lr_inp.shape} for LR and {hr_tgt.shape} for HR")
        self.preloaded_slides.sort(key=lambda x: x['sampleID'])


    def _load_mat(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"File {path} does not exist.")
        mat_data = sio.loadmat(path)
        return mat_data
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        lr_inp = self.preloaded_slides[idx]['lr_inp']
        hr_tgt = self.preloaded_slides[idx]['hr_tgt']
        min_max_LC_vals = self.preloaded_slides[idx]['min_max_LC_vals']
        LT_lr = self.preloaded_slides[idx]['LT_lr']
        LT_hr = self.preloaded_slides[idx]['LT_hr']
        INT_lr = self.preloaded_slides[idx]['INT_lr'] if self.use_intensity else None
        INT_hr = self.preloaded_slides[idx]['INT_hr'] if self.use_intensity else None
        return {"lr_inp": lr_inp, "hr_tgt": hr_tgt, "min_max_LC_vals": min_max_LC_vals, "LT_hr": LT_hr, "INT_hr": INT_hr, "LT_lr": LT_lr, "INT_lr": INT_lr}

def load_roi_data_LC(lr_data_dir, hr_data_dir, batch_size, image_size,use_intensity=True,channels=[1,2,4]):
    data = RoiDataset_LC(
        lr_dir=lr_data_dir,
        hr_dir=hr_data_dir,
        image_size=image_size,
        use_intensity=use_intensity,
        channels=channels,
    )
  
    loader = DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False,pin_memory=True
    )
    while True:
        yield from loader