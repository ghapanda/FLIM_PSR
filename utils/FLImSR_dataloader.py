import numpy as np
import os, glob
from torch.utils.data import DataLoader, Dataset
import re
import numpy as np
from tqdm import tqdm
import scipy.io as sio

    
class RoiDataset(Dataset):
    def __init__(self, lr_dir, hr_dir,image_size=256,use_lifetime=True,use_intensity=True,channels=[1,2,4],target_snr_db=None):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.channels = channels
        self.image_size = image_size
        self.use_intensity = use_intensity
        self.use_lifetime = use_lifetime
        self.channels = channels
        self.target_snr_db = target_snr_db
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
            for ch in self.channels:
                # ---------- Load LR Input ----------
                fname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.lr_dir, fname)

                mat_data = self._load_mat(path)
                if self.use_lifetime:
                    LTImg = mat_data['LT_crop'].astype('float32')
                    in_channels.append(LTImg)
                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
                    in_channels.append(INTImg)

                # ---------- Load HR Target ----------
           
                tname = f'roi_{roi_id}_image_{sample_name}_Ch{ch}.mat'
                path = os.path.join(self.hr_dir, tname)

                mat_data = self._load_mat(path)

                if self.use_lifetime:
                    LTImg = mat_data['LT_crop'].astype('float32')
                    tgt_channels.append(LTImg)

                if self.use_intensity:
                    INTImg = mat_data['INT_crop'].astype('float32')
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
                    'sampleID': sampleID
                })
            else:
                self.preloaded_slides.append({
                    'lr_inp': lr_inp,
                    'hr_tgt': hr_tgt,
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

        if self.target_snr_db is not None:
            lr_inp_noise = self.preloaded_slides[idx]['lr_inp_noise']
            return lr_inp, hr_tgt, lr_inp_noise 
        else:
            return lr_inp, hr_tgt

def load_roi_data(lr_data_dir, hr_data_dir, batch_size, image_size,use_lifetime=True,use_intensity=True,channels=[1,2,4],target_snr_db = None):
    data = RoiDataset(
        lr_dir=lr_data_dir,
        hr_dir=hr_data_dir,
        image_size=image_size,
        use_lifetime=use_lifetime,
        use_intensity=use_intensity,
        channels=channels,
        target_snr_db=target_snr_db
    )
  
    loader = DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False,pin_memory=True
    )
    while True:
        yield from loader


