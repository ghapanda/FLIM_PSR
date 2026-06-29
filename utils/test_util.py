import patchify

import blobfile as bf
from mpi4py import MPI
import os, glob
import mat73 # to load .mat files saved with version 7.3
from torch.utils.data import DataLoader, Dataset
import re
import numpy as np
import torch as th
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.io import savemat
import os, glob, random
def sample_mat_data_wsi(
    input_dir, target_dir,save_dir, batch_size, image_size, 
      scale,model,use_intensity=False,channels=[1,2,4],
      normalize=True,clip=True, 
    save_normalized_images=False,
    sigma=0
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
    all_inputs = glob.glob(os.path.join(input_dir, '*.mat'))
    if not target_dir:
        raise ValueError("unspecified data directory")
    all_targets = glob.glob(os.path.join(target_dir, '*.mat'))


    test_samples = PairedMATDataset_test(
        image_size,
        all_inputs,
        all_targets,
        shard=MPI.COMM_WORLD.Get_rank(),
        num_shards=MPI.COMM_WORLD.Get_size(),
        scale=scale,
        use_intensity=use_intensity,
        channels=channels,
        normalize=normalize,
        clip=clip,
        sigma=sigma
    )
    for iter in range(0, 1):
        # set random seeds
        random.seed(iter)
        np.random.seed(iter)
        th.manual_seed(iter)
        if sigma is not None:
            save_dir = os.path.join(save_dir, f'test_wsi_noiseSigma={sigma}')
        else:
            save_dir = os.path.join(save_dir, 'testrun_'+str(iter))
        os.makedirs(save_dir, exist_ok=True)
        for i in range(len(test_samples)):

            # sampleID, patchified_sample, raw_inp, tag,  stride = test_samples[i]
            sampleID = test_samples[i]['sampleID']
            stride = test_samples[i]['step']
            # unpatchified
            tag = test_samples[i]['hr_tgt']
            raw_inp = test_samples[i]['lr_inp_raw'] # unpatchified low resolution input for visualization
            noise_pattern = test_samples[i]['noise_pattern'] # unpatchified noise pattern for visualization
            raw_inp_noisy = test_samples[i]['lr_inp_noise_raw'] # unpatchified noisy low resolution input for visualization
            # patchified 
            pachified_noisy_sample = test_samples[i]['lr_inp_noise']
            patchified_sample = test_samples[i]['lr_inp']
            patch_shape = patchified_sample.shape
            clean_patches= patchified_sample.reshape(patch_shape[0]*patch_shape[1],*patch_shape[2:])
            clean_patches = F.interpolate(th.from_numpy(clean_patches), scale_factor=scale, mode='bilinear', align_corners=False) # upsample the clean patches to match the model input size
            noisy_patches = pachified_noisy_sample.reshape(patch_shape[0]*patch_shape[1],*patch_shape[2:])
       
            loader = DataLoader(
                    dataset=noisy_patches, batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False
                )

            # run the model 
            output_patches,input_patches = yield_patches(
                loader, model, scale)
            assert output_patches.shape[0]==input_patches.shape[0] == patch_shape[1]*patch_shape[0], "Output patches shape mismatch"
            output_patches = output_patches.reshape(patch_shape[0], patch_shape[1], *output_patches.shape[1:])
            input_patches = input_patches.reshape(patch_shape[0], patch_shape[1], *input_patches.shape[1:])
            clean_patches = clean_patches.reshape(patch_shape[0], patch_shape[1], *clean_patches.shape[1:])
            print("Reconstructing image from patches...")
            out = unpatchify(output_patches, scale=scale, stride=stride, num_channels=output_patches.shape[2])
            inp = unpatchify(input_patches, scale=scale, stride=stride, num_channels=input_patches.shape[2])
            inp_clean = unpatchify(clean_patches, scale=scale, stride=stride, num_channels=clean_patches.shape[2])

            num_channels=out.shape[0]
            for c in range(num_channels):
                img= out[c]
                hr_img= tag[c]

                lr_img_noisy = inp[c]
                lr_img = inp_clean[c] # downsample the reconstructed image to match the low resolution input
                lr_img_raw =  raw_inp[c] # raw low resolution image
                lr_img_noisy_raw = raw_inp_noisy[c] # raw low resolution image with noise
                noise = noise_pattern[c] # noise pattern

                mdic = {"out_img": img, "hr_img": hr_img, "lr_img_noisy": lr_img_noisy,"lr_img_clean": lr_img, "lr_img_clean_raw": lr_img_raw,"lr_img_noisy_raw": lr_img_noisy_raw,"noise": noise}
                savemat(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}.mat"), mdic)
               # Normalize img
                if save_normalized_images:
                        min_val = np.min(hr_img)
                        max_val = np.max(hr_img)
                        if max_val > min_val:
                            img = (img - min_val) / (max_val - min_val)
                        else:
                            img = np.zeros_like(img)  # Handle constant image case

                        # Extract and normalize lr_img
                        # min_val_lr = np.min(lr_img)
                        # max_val_lr = np.max(lr_img)
                        min_val_lr = np.min(hr_img)
                        max_val_lr = np.max(hr_img)
                        if max_val_lr > min_val_lr:
                            lr_img = (lr_img - min_val_lr) / (max_val_lr - min_val_lr)
                            lr_img_raw = (lr_img_raw - min_val_lr) / (max_val_lr - min_val_lr)
                        else:
                            lr_img = np.zeros_like(lr_img)  # Handle constant image case
                            lr_img_raw = np.zeros_like(lr_img_raw)  # Handle constant image case

                        # Extract and normalize hr_img
                        min_val_hr = np.min(hr_img)
                        max_val_hr = np.max(hr_img)
                        if max_val_hr > min_val_hr:
                            hr_img = (hr_img - min_val_hr) / (max_val_hr - min_val_hr)
                        else:
                            hr_img = np.zeros_like(hr_img)  # Handle constant image case
                  
                os.makedirs(save_dir, exist_ok=True)

                # Save the images in the step-specific directory
                plt.imsave(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}_SR.png"), img)
                plt.imsave(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}_LR.png"), lr_img)
                plt.imsave(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}_LR_raw.png"), lr_img_raw)
                plt.imsave(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}_LR_raw_noisy.png"), lr_img_noisy_raw)
                plt.imsave(os.path.join(save_dir, f"seed_{iter}_{i}_Ch{c+1}_SR_GT.png"), hr_img)
                print(f"Saved images for sample {sampleID}, channel {c+1} in {save_dir}")


def yield_patches(loader, model, scale):
    output_patches = []
    input_patches = []
    for i, lr_batch in enumerate(loader):
        lr_batch=F.interpolate(lr_batch, scale_factor=scale, mode='bilinear', align_corners=False)
        input_patches.append(lr_batch)
        lr_batch = lr_batch.to(next(model.parameters()).device)
        with th.no_grad():
            # Generate samples using the diffusion model
            samples = model(lr_batch)
        output_patches.append(samples.cpu()) #patches belong to the WSI

    output_patches=th.cat(output_patches, dim=0)  # Concatenate all patches along the batch dimension
    input_patches=th.cat(input_patches, dim=0)  # Concatenate all patches along the batch dimension
    return output_patches, input_patches

def unpatchify(patches, scale=5, stride=1, num_channels=3):
    """
    Reconstructs an image from its patches.
    
    :param patches: 5D tensor of shape (num_patches_y, num_patches_x, num_channels, patch_height, patch_width)
    :param original_shape: tuple (height, width) of the original image size
    :param num_channels: number of channels in the image
    :param step: step size used during patchification
    :return: reconstructed image as a 3D tensor of shape ( num_channels,height, width)
    """
    num_patches_y, num_patches_x, _, patch_height, patch_width = patches.shape
    height=stride*scale*(num_patches_y-1)  + patch_height
    width=stride*scale*(num_patches_x-1) + patch_width
    patches=patches.permute(2,0,1,3,4)  # (num_patches_y, num_patches_x,num_channels,  patch_height, patch_width) to (num_channels, num_patches_y, num_patches_x, patch_height, patch_width)
    patches=patches.numpy()
    reconstructed_image = np.zeros((num_channels, height, width), dtype=patches.dtype)
    for c in range(num_channels):
        reconstructed_image[c] = patchify.unpatchify(patches[c], (height, width))
    return reconstructed_image

class PairedMATDataset_test(Dataset):
    def __init__(self,high_patch_size,input_images, target_images, shard=0, num_shards=1,scale=2,use_intensity=False,channels=[1,2,4],normalize=True,clip=True,sigma=0):
        self.normalize=normalize
        self.clip=clip
        self.high_patch_size=high_patch_size
        self.scale=scale
        self.low_patch_size=self.high_patch_size//scale
        self.input_images = input_images[shard:][::num_shards]
        self.target_images = target_images[shard:][::num_shards]
        self.input_fnames = [os.path.basename(fp) for fp in self.input_images]
        self.target_fnames = [os.path.basename(fp) for fp in self.target_images]
        self.common_fnames = self.input_fnames
        self.use_intensity=use_intensity
        self.channels=channels
        self.sample_names=[]
        for fname in self.common_fnames:
            match=re.match(r"Image_(.+?)_Ch\d+\.mat",fname)
            if match:
                self.sample_names.append(match.group(1))
        self.sample_names=list(set(self.sample_names))
        self.sigma = sigma

    def __len__(self):
        return len(self.sample_names)

    def __getitem__(self, idx):
        sampleID = self.sample_names[idx]
        in_channels = []
        tgt_channels = []
        in_channels_raw=[]
        in_channels_noisy=[]
        in_channels_noisy_raw=[]
        
        for ch in self.channels:
            path='Image_'+sampleID+'_Ch'+str(ch)+'.mat'
            path=self.input_images[self.input_fnames.index(path)]
            with bf.BlobFile(path,'rb') as f:
                
                if self.use_intensity:
                    mat_data=mat73.loadmat(f,only_include=['LTImg','INTImg'])
                else:
                    mat_data=mat73.loadmat(f,only_include='LTImg')
                LTImg=mat_data['LTImg'].astype('float32')
                noise = (np.random.randn(*LTImg.shape) * self.sigma).astype('float32') if self.sigma > 0 else np.zeros_like(LTImg, dtype='float32')
                #logic to calculate the step size for patchify
                H,W =LTImg.shape #(H,W)
                n=np.ceil(H/self.low_patch_size)
                n=self.low_patch_size-(n*self.low_patch_size-H)/(n-1)
                m=np.ceil(W/self.low_patch_size)
                m=self.low_patch_size-(m*self.low_patch_size-W)/(m-1)
                # print(m,n)
                step=min(int(np.ceil(n)),int(np.ceil(m)))

                if self.clip:
                    p2=np.percentile(LTImg,99.5) #clip the noisy values that skew the data
                    LTImg=np.clip(LTImg,0,p2)  #clip negative values to 0
                if self.normalize:
                    min_val=np.min(LTImg)
                    max_val=np.max(LTImg)
                    LTImg=(LTImg-min_val)/(max_val-min_val) #normalize the data to [0,1]
                

                in_channels_raw.append(LTImg)  #keep the raw image for visualization
                LTImg_noisy = LTImg + noise
                LTImg_noisy = np.clip(LTImg_noisy, 0, 1)  # Ensure no negative values after adding noise
                in_channels_noisy_raw.append(LTImg_noisy)  #keep the raw noisy
                LTImg = patchify.patchify(LTImg, (self.low_patch_size, self.low_patch_size), step=step)
                in_channels.append(LTImg)
                LTImg_noisy = patchify.patchify(LTImg_noisy, (self.low_patch_size, self.low_patch_size), step=step)
                in_channels_noisy.append(LTImg_noisy)

                #load the intensity image 
                if self.use_intensity:
                    INTImg=mat_data['INTImg'].astype('float32')
                    if self.clip:
                        p2_intensity=np.percentile(INTImg,99.5)
                        INTImg=np.clip(INTImg,0,p2_intensity)  #clip negative values
                    if self.normalize:
                        min_val=np.min(INTImg)
                        max_val=np.max(INTImg)
                        INTImg=(INTImg-min_val)/(max_val-min_val) #normalize the data to [0,1]
                    in_channels_raw.append(INTImg)  #keep the raw intensity image for visualization
                    noise = (np.random.randn(*INTImg.shape) * self.sigma).astype('float32') if self.sigma > 0 else np.zeros_like(INTImg, dtype='float32')
                    INTImg_noisy = INTImg + noise
                    INTImg_noisy = np.clip(INTImg_noisy, 0, 1)  # Ensure no negative values after adding noise
                    in_channels_noisy_raw.append(INTImg_noisy)  #keep the raw noisy intensity
                    INTImg = patchify.patchify(INTImg, (self.low_patch_size, self.low_patch_size), step=step)
                    in_channels.append(INTImg)
                    INTImg_noisy = patchify.patchify(INTImg_noisy, (self.low_patch_size, self.low_patch_size), step=step)
                    in_channels_noisy.append(INTImg_noisy)
            #load the high res target but dont patchify it
            try:
                path=self.target_images[self.target_fnames.index('Image_'+sampleID+'_Ch'+str(ch)+'.mat')]
            except:
                path=self.target_images[self.target_fnames.index('Image_'+sampleID+'_01_Ch'+str(ch)+'.mat')]
            with bf.BlobFile(path,'rb') as f:
                if self.use_intensity:
                    mat_data=mat73.loadmat(f,only_include=['LTImg','INTImg'])
                else:
                    mat_data=mat73.loadmat(f,only_include='LTImg')
                LTImg=mat_data['LTImg'].astype('float32')

                if self.clip:
                    # p2=np.percentile(LTImg,99.5) #clip the noisy values that skew the data
                    LTImg=np.clip(LTImg,0,p2) #clip negative values to 0
                   
                if self.normalize:
                    min_val=np.min(LTImg)
                    max_val=np.max(LTImg)
                    LTImg=(LTImg-min_val)/(max_val-min_val)

                tgt_channels.append(LTImg)
                 # SANITY CHECK START
                H,W =LTImg.shape #(H,W)
                n_=np.ceil(H/self.high_patch_size)
                n_=self.high_patch_size-(n_*self.high_patch_size-H)/(n_-1)
                m_=np.ceil(W/self.high_patch_size)
                m_=self.high_patch_size-(m_*self.high_patch_size-W)/(m_-1)
                step_=min(int(n_),int(m_))
                 #SANITY CHECK END
                if self.use_intensity:
                    INTImg=mat_data['INTImg'].astype('float32')

                    if self.clip:
                        # p2_intensity=np.percentile(INTImg,99.5)
                        INTImg=np.clip(INTImg,0,p2_intensity)  #clip negative values
                    if self.normalize:
                        min_val=np.min(INTImg)
                        max_val=np.max(INTImg)
                        INTImg=(INTImg-min_val)/(max_val-min_val) #normalize the data to [0,1]

                    tgt_channels.append(INTImg)
 
        lr_inp = np.stack(in_channels, axis=0)
        hr_tgt = np.stack(tgt_channels, axis=0)
        lr_inp_raw=np.stack(in_channels_raw, axis=0)
        lr_inp_noise=np.stack(in_channels_noisy, axis=0)
        lr_inp_noise_raw=np.stack(in_channels_noisy_raw, axis=0)
          
        if self.use_intensity:
            assert (lr_inp.shape[0]==len(self.channels)*2 and hr_tgt.shape[0]==len(self.channels)*2)

        else:
            assert (lr_inp.shape[0]==len(self.channels) and hr_tgt.shape[0]==len(self.channels))
       
        lr_inp = lr_inp.transpose(1,2,0,3,4)  
        lr_inp_noise = lr_inp_noise.transpose(1,2,0,3,4)

        return {"sampleID": sampleID,"lr_inp_noise": lr_inp_noise,"lr_inp": lr_inp,"lr_inp_noise_raw": lr_inp_noise_raw, "noise_pattern": lr_inp_noise_raw - lr_inp_raw, "lr_inp_raw": lr_inp_raw, "hr_tgt": hr_tgt, "step": step}


if __name__=="__main__":

    _ = sample_mat_data_wsi(
        input_dir=r"P:\Project_FLImSR\Data\Ims\5x\test",target_dir= r"P:\Project_FLImSR\Data\Ims\1x\test", batch_size=2, image_size=960, normalize=False, scale=5, channels=[1,2,4],
    clip=False)

