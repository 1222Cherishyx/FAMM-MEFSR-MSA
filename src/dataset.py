import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import warnings

DATASET_FEAT_DIMS = {
    'MOSI':  {'text': 300, 'audio': 74, 'visual': 47},
    'MOSEI': {'text': 300, 'audio': 74, 'visual': 35},
    'SIMS':  {'text': 768, 'audio': 768, 'visual': 768},
}


class MultimodalDataset(Dataset):

    TEXT_KEYS = ['text', 'text_feat', 'text_features', 'glove', 'glove_vectors',
                 'language', 'words', 'word_embeddings']
    AUDIO_KEYS = ['audio', 'audio_feat', 'audio_features', 'covarep', 'acoustic']
    VISUAL_KEYS = ['visual', 'vision', 'visual_feat', 'visual_features',
                   'facet', 'facet42', 'facet_41', 'visual_facet']
    CLIP_TEXT_KEYS = ['clip_text', 'clip_text_feat', 'clip_txt']
    CLIP_IMAGE_KEYS = ['clip_image', 'clip_vis', 'clip_image_feat', 'clip_visual']
    LABEL_KEYS = ['label', 'labels', 'regression_labels', 'sentiment', 'opinion_labels']

    VAL_KEYS = ['val', 'valid', 'validation', 'dev', 'development']

    def __init__(self, data_dir, split='train', dataset_name=None,
                 max_text_len=50, max_audio_len=500, max_visual_len=50,
                 num_classes=2):
        
        self.data_dir = data_dir
        self.split = split
        self.dataset_name = dataset_name
        self.max_text_len = max_text_len
        self.max_audio_len = max_audio_len
        self.max_visual_len = max_visual_len
        self.num_classes = num_classes

        if dataset_name and dataset_name in DATASET_FEAT_DIMS:
            self.text_dim = DATASET_FEAT_DIMS[dataset_name]['text']
            self.audio_dim = DATASET_FEAT_DIMS[dataset_name]['audio']
            self.visual_dim = DATASET_FEAT_DIMS[dataset_name]['visual']
        else:
            self.text_dim = 300  
            self.audio_dim = 74   
            self.visual_dim = 47  

        self.text_feats = None
        self.audio_feats = None
        self.visual_feats = None
        self.clip_text_feats = None
        self.clip_image_feats = None
        self.labels = None
        self.has_clip = False

        self.is_variable_length = False

        self._load_data()

    def _load_data(self):

        aligned_pkl = os.path.join(self.data_dir, 'aligned_50.pkl')
        if os.path.exists(aligned_pkl):
            print(f"[dataset] Found aligned_50.pkl, loading...")
            self._load_aligned_pkl(aligned_pkl)
            return

        unaligned_pkl = os.path.join(self.data_dir, 'unaligned_50.pkl')
        if os.path.exists(unaligned_pkl):
            print(f"[dataset] Found unaligned_50.pkl (no aligned available), loading...")
            self._load_aligned_pkl(unaligned_pkl)
            return

        pkl_path = os.path.join(self.data_dir, f'{self.split}.pkl')
        npz_path = os.path.join(self.data_dir, f'{self.split}.npz')

        if os.path.exists(pkl_path):
            print(f"[dataset] Found {self.split}.pkl, loading...")
            self._load_pkl(pkl_path)
            return

        if os.path.exists(npz_path):
            print(f"[dataset] Found {self.split}.npz, loading...")
            self._load_npz(npz_path)
            return

        standard_dir = os.path.join(self.data_dir, 'standard')
        for fname in os.listdir(standard_dir) if os.path.isdir(standard_dir) else []:
            fpath = os.path.join(standard_dir, fname)
            if fname.endswith('.pkl'):
                print(f"[dataset] Found standard/{fname}, loading...")
                self._load_aligned_pkl(fpath)
                return

        raise FileNotFoundError(
            f"Cannot find data files for split '{self.split}' in {self.data_dir}. "
            f"Expected: aligned_50.pkl, {self.split}.pkl, or {self.split}.npz.\n"
            f"Please check the data directory structure."
        )

    def _normalize_split_name(self, split):
        if split == 'val':
            return ['val', 'valid', 'validation', 'dev', 'development']
        elif split == 'train':
            return ['train', 'training']
        elif split == 'test':
            return ['test', 'testing']
        return [split]

    def _find_split_in_dict(self, data_dict):
        split_candidates = self._normalize_split_name(self.split)
        for candidate in split_candidates:
            if candidate in data_dict:
                return data_dict[candidate]
        available_keys = list(data_dict.keys())
        print(f"[dataset] Split '{self.split}' not found. Available keys: {available_keys}")
        raise KeyError(f"Cannot find split '{self.split}' in data dict. Available: {available_keys}")

    def _load_aligned_pkl(self, pkl_path):

        print(f"[dataset] Loading aligned pkl from {pkl_path}")
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        print(f"[dataset] Data type: {type(data).__name__}")

        if not isinstance(data, dict):
            raise ValueError(f"Expected dict format, got {type(data)}")

        top_keys = list(data.keys())
        print(f"[dataset] Top-level keys: {top_keys[:10]}... (total: {len(top_keys)})")

        split_candidates = self._normalize_split_name(self.split)
        is_split_nested = any(c in top_keys for c in ['train', 'val', 'valid', 'dev', 'test'])

        if is_split_nested:

            split_data = self._find_split_in_dict(data)
            self._parse_split_data(split_data)
        else:
           
            self._parse_mmsdk_format(data)

    def _parse_split_data(self, split_data):
       
        if isinstance(split_data, dict):

            keys = list(split_data.keys())
            print(f"[dataset] Split data keys: {keys}")

            self.text_feats = self._find_key_in_dict(split_data, self.TEXT_KEYS)
            self.audio_feats = self._find_key_in_dict(split_data, self.AUDIO_KEYS)
            self.visual_feats = self._find_key_in_dict(split_data, self.VISUAL_KEYS)
            self.clip_text_feats = self._find_key_in_dict(split_data, self.CLIP_TEXT_KEYS)
            self.clip_image_feats = self._find_key_in_dict(split_data, self.CLIP_IMAGE_KEYS)
            self.labels = self._find_key_in_dict(split_data, self.LABEL_KEYS)

            self.has_clip = (self.clip_text_feats is not None and
                             self.clip_image_feats is not None)

            self._process_variable_length_features()

        elif isinstance(split_data, list):
            print(f"[dataset] Split data is list with {len(split_data)} samples")
            self._parse_sample_list(split_data)

        elif isinstance(split_data, np.ndarray):
            print(f"[dataset] Split data is ndarray with shape {split_data.shape}")
            self.labels = self._process_labels(split_data)
            raise ValueError("Single ndarray split data - need separate feature files")

        else:
            raise ValueError(f"Unknown split data format: {type(split_data)}")

    def _parse_sample_list(self, sample_list):
        text_list = []
        audio_list = []
        visual_list = []
        label_list = []

        for i, sample in enumerate(sample_list):
            if isinstance(sample, dict):
                text_list.append(self._find_key_in_dict(sample, self.TEXT_KEYS))
                audio_list.append(self._find_key_in_dict(sample, self.AUDIO_KEYS))
                visual_list.append(self._find_key_in_dict(sample, self.VISUAL_KEYS))
                label_list.append(self._find_key_in_dict(sample, self.LABEL_KEYS))
            elif isinstance(sample, (tuple, list)):
                if len(sample) >= 4:
                    text_list.append(sample[0])
                    visual_list.append(sample[1])
                    audio_list.append(sample[2])
                    label_list.append(sample[3])
                elif len(sample) >= 2:
                    text_list.append(sample[0])
                    label_list.append(sample[-1])
            else:
                print(f"[dataset] Warning: skipping unknown sample format at index {i}")

        self.text_feats = text_list
        self.audio_feats = audio_list
        self.visual_feats = visual_list
        self.labels = np.array([self._process_single_label(l) for l in label_list])
        self.is_variable_length = True

    def _parse_mmsdk_format(self, data):
        top_keys = list(data.keys())
        print(f"[dataset] Attempting MMSDK format parsing...")

        feature_indicators = ['covarep', 'glove', 'facet', 'COVAREP', 'Facet',
                              'Visual', 'Acoustic', 'Language', 'Words',
                              'Labels', 'Opinion']
        is_feature_keyed = any(any(ind in k for ind in feature_indicators) for k in top_keys[:5])

        if is_feature_keyed:
            print(f"[dataset] Detected feature-keyed MMSDK format")
            self._parse_feature_keyed_mmsdk(data)
        else:
            print(f"[dataset] Unknown MMSDK format, attempting generic parsing")
            self._parse_segment_keyed_mmsdk(data)

    def _parse_feature_keyed_mmsdk(self, data):
        text_key = None
        audio_key = None
        visual_key = None
        label_key = None

        for k in data.keys():
            k_lower = k.lower()
            if any(ind in k_lower for ind in ['word', 'language', 'glove', 'text', 'timestamped']):
                text_key = k
            elif any(ind in k_lower for ind in ['covarep', 'acoustic', 'audio']):
                audio_key = k
            elif any(ind in k_lower for ind in ['facet', 'visual', 'face']):
                visual_key = k
            elif any(ind in k_lower for ind in ['label', 'opinion', 'sentiment']):
                label_key = k

        print(f"[dataset] MMSDK feature keys: text={text_key}, audio={audio_key}, "
              f"visual={visual_key}, label={label_key}")

        if label_key is None:
            raise ValueError(f"Cannot find label key in MMSDK data. Available: {list(data.keys())}")

        segment_ids = list(data[label_key].keys())
        print(f"[dataset] Total segments: {len(segment_ids)}")

        import re
        pattern = re.compile(r'(.*)\[.*\]')

        train_ids, val_ids, test_ids = self._get_split_ids(segment_ids, pattern)

        if self.split == 'train':
            target_ids = train_ids
        elif self.split in ['val', 'valid', 'dev']:
            target_ids = val_ids
        elif self.split == 'test':
            target_ids = test_ids
        else:
            target_ids = train_ids

        print(f"[dataset] {self.split} split: {len(target_ids)} segments")

        text_feats = []
        audio_feats = []
        visual_feats = []
        labels = []

        for seg_id in target_ids:
            label_data = self._extract_mmsdk_feature(data[label_key], seg_id)
            if label_data is not None:
                labels.append(label_data)

            if text_key and text_key in data:
                feat = self._extract_mmsdk_feature(data[text_key], seg_id)
                if feat is not None:
                    text_feats.append(feat)

            if audio_key and audio_key in data:
                feat = self._extract_mmsdk_feature(data[audio_key], seg_id)
                if feat is not None:
                    audio_feats.append(feat)

            if visual_key and visual_key in data:
                feat = self._extract_mmsdk_feature(data[visual_key], seg_id)
                if feat is not None:
                    visual_feats.append(feat)

        self.text_feats = text_feats if text_feats else None
        self.audio_feats = audio_feats if audio_feats else None
        self.visual_feats = visual_feats if visual_feats else None

        self.labels = np.array([self._process_single_label(l) for l in labels])
        self.is_variable_length = True
        self.has_clip = False

        self._detect_feature_dims()

        print(f"[dataset] Loaded {len(self.labels)} samples for {self.split}")
        print(f"[dataset] Feature dims: text={self.text_dim}, audio={self.audio_dim}, "
              f"visual={self.visual_dim}")

    def _extract_mmsdk_feature(self, feature_dict, segment_id):
        if segment_id not in feature_dict:
            return None
        seg_data = feature_dict[segment_id]
        if isinstance(seg_data, dict):
            if 'features' in seg_data:
                feat = seg_data['features']
                if isinstance(feat, np.ndarray):
                    return feat
                elif isinstance(feat, list):
                    return np.array(feat)
        elif isinstance(seg_data, np.ndarray):
            return seg_data
        elif isinstance(seg_data, list):
            return np.array(seg_data)
        return None

    def _parse_segment_keyed_mmsdk(self, data):
        segment_ids = list(data.keys())
        print(f"[dataset] Segment-keyed format: {len(segment_ids)} segments")

        text_feats = []
        audio_feats = []
        visual_feats = []
        labels = []

        for seg_id in segment_ids:
            seg_data = data[seg_id]
            if isinstance(seg_data, dict):
                text_feats.append(self._find_key_in_dict(seg_data, self.TEXT_KEYS))
                audio_feats.append(self._find_key_in_dict(seg_data, self.AUDIO_KEYS))
                visual_feats.append(self._find_key_in_dict(seg_data, self.VISUAL_KEYS))
                labels.append(self._find_key_in_dict(seg_data, self.LABEL_KEYS))
            elif isinstance(seg_data, (tuple, list)) and len(seg_data) >= 4:
                text_feats.append(seg_data[0])
                visual_feats.append(seg_data[1])
                audio_feats.append(seg_data[2])
                labels.append(seg_data[3])

        n = len(labels)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        if self.split == 'train':
            idx_range = range(0, train_end)
        elif self.split in ['val', 'valid', 'dev']:
            idx_range = range(train_end, val_end)
        else:
            idx_range = range(val_end, n)

        idx_list = list(idx_range)
        self.text_feats = [text_feats[i] for i in idx_list] if text_feats else None
        self.audio_feats = [audio_feats[i] for i in idx_list] if audio_feats else None
        self.visual_feats = [visual_feats[i] for i in idx_list] if visual_feats else None
        self.labels = np.array([self._process_single_label(labels[i]) for i in idx_list])
        self.is_variable_length = True
        self.has_clip = False

    def _get_split_ids(self, segment_ids, pattern):
        try:
            from mmsdk import mmdatasdk
            if self.dataset_name == 'MOSI':
                train_ids = mmdatasdk.cmu_mosi.standard_folds.standard_train_fold
                val_ids = mmdatasdk.cmu_mosi.standard_folds.standard_valid_fold
                test_ids = mmdatasdk.cmu_mosi.standard_folds.standard_test_fold
            elif self.dataset_name == 'MOSEI':
                train_ids = mmdatasdk.cmu_mosei.standard_folds.standard_train_fold
                val_ids = mmdatasdk.cmu_mosei.standard_folds.standard_valid_fold
                test_ids = mmdatasdk.cmu_mosei.standard_folds.standard_test_fold
            else:
                raise ImportError("No standard folds for this dataset")
            return train_ids, val_ids, test_ids
        except (ImportError, AttributeError):
            print("[dataset] mmsdk not available, using 70/15/15 ratio split")
            # 按比例划分
            n = len(segment_ids)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            return set(segment_ids[:train_end]), set(segment_ids[train_end:val_end]), set(segment_ids[val_end:])

    def _process_variable_length_features(self):
        if isinstance(self.text_feats, list):
            self.is_variable_length = True
            if len(self.text_feats) > 0:
                sample = self.text_feats[0]
                if isinstance(sample, np.ndarray) and sample.ndim >= 2:
                    self.text_dim = sample.shape[-1] if self.dataset_name is None else self.text_dim
                elif isinstance(sample, np.ndarray) and sample.ndim == 1:
                    self.text_dim = sample.shape[0] if self.dataset_name is None else self.text_dim
        elif isinstance(self.text_feats, np.ndarray):
            if self.text_feats.ndim == 3:
                self.is_variable_length = False
                self.text_dim = self.text_feats.shape[-1]
            elif self.text_feats.ndim == 2:
                self.is_variable_length = False
                self.text_dim = self.text_feats.shape[-1]

        for feat_name in ['audio_feats', 'visual_feats']:
            feat = getattr(self, feat_name)
            dim_name = feat_name.replace('_feats', '_dim').replace('audio_', 'audio_').replace('visual_', 'visual_')
            if isinstance(feat, list) and len(feat) > 0:
                sample = feat[0]
                if isinstance(sample, np.ndarray):
                    if sample.ndim >= 2:
                        actual_dim = sample.shape[-1]
                        setattr(self, dim_name, actual_dim)
                    elif sample.ndim == 1:
                        actual_dim = sample.shape[0]
                        setattr(self, dim_name, actual_dim)
            elif isinstance(feat, np.ndarray) and feat.ndim >= 2:
                setattr(self, dim_name, feat.shape[-1])

        if isinstance(self.labels, list):
            self.labels = np.array([self._process_single_label(l) for l in self.labels])
        elif isinstance(self.labels, np.ndarray):
            self.labels = self._process_labels(self.labels)

        self._detect_feature_dims()

        print(f"[dataset] is_variable_length={self.is_variable_length}")
        print(f"[dataset] Feature dims: text={self.text_dim}, audio={self.audio_dim}, "
              f"visual={self.visual_dim}")
        print(f"[dataset] Loaded {len(self.labels)} samples for {self.split}")

    def _detect_feature_dims(self):
        if self.text_feats is not None:
            if isinstance(self.text_feats, list) and len(self.text_feats) > 0:
                sample = self.text_feats[0]
                if isinstance(sample, np.ndarray):
                    detected_dim = sample.shape[-1] if sample.ndim >= 2 else sample.shape[0]
                    if self.dataset_name is None:
                        self.text_dim = detected_dim
                    else:
                        expected = DATASET_FEAT_DIMS.get(self.dataset_name, {}).get('text', 300)
                        if detected_dim != expected:
                            print(f"[dataset] Warning: text dim {detected_dim} != expected {expected}, "
                                  f"using detected value")
                            self.text_dim = detected_dim

        if self.audio_feats is not None:
            if isinstance(self.audio_feats, list) and len(self.audio_feats) > 0:
                sample = self.audio_feats[0]
                if isinstance(sample, np.ndarray):
                    detected_dim = sample.shape[-1] if sample.ndim >= 2 else sample.shape[0]
                    if self.dataset_name is None:
                        self.audio_dim = detected_dim
                    else:
                        expected = DATASET_FEAT_DIMS.get(self.dataset_name, {}).get('audio', 74)
                        if detected_dim != expected:
                            print(f"[dataset] Warning: audio dim {detected_dim} != expected {expected}, "
                                  f"using detected value")
                            self.audio_dim = detected_dim

        if self.visual_feats is not None:
            if isinstance(self.visual_feats, list) and len(self.visual_feats) > 0:
                sample = self.visual_feats[0]
                if isinstance(sample, np.ndarray):
                    detected_dim = sample.shape[-1] if sample.ndim >= 2 else sample.shape[0]
                    if self.dataset_name is None:
                        self.visual_dim = detected_dim
                    else:
                        expected = DATASET_FEAT_DIMS.get(self.dataset_name, {}).get('visual', 47)
                        if detected_dim != expected:
                            print(f"[dataset] Warning: visual dim {detected_dim} != expected {expected}, "
                                  f"using detected value")
                            self.visual_dim = detected_dim

    def _process_labels(self, label_data):
        if isinstance(label_data, np.ndarray):
            labels = label_data.flatten()
        elif isinstance(label_data, list):
            labels = np.array(label_data).flatten()
        else:
            labels = np.array(label_data).flatten()

        if self.num_classes == 2:
            labels = (labels >= 0).astype(np.int64)
        elif self.num_classes == 5:
            labels = np.clip(np.round(labels * 5 / 6 + 2.5), 0, 4).astype(np.int64)
        elif self.num_classes == 7:
            labels = np.clip(np.round(labels + 3), 0, 6).astype(np.int64)

        return labels

    def _process_single_label(self, label):
        if isinstance(label, np.ndarray):
            val = label.flatten()[0]
        elif isinstance(label, (list, tuple)):
            val = label[0] if len(label) > 0 else 0.0
        else:
            val = float(label)

        if self.num_classes == 2:
            return 1 if val >= 0 else 0
        elif self.num_classes == 5:
            return int(np.clip(np.round(val * 5 / 6 + 2.5), 0, 4))
        elif self.num_classes == 7:
            return int(np.clip(np.round(val + 3), 0, 6))
        return int(val)

    def _load_pkl(self, pkl_path):
        print(f"[dataset] Loading pkl from {pkl_path}")
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            self._parse_split_data(data)
        elif isinstance(data, list):
            self._parse_sample_list(data)
        elif isinstance(data, np.ndarray):
            raise ValueError("Single ndarray format not supported")
        else:
            raise ValueError(f"Unsupported pkl data format: {type(data)}")

    def _load_npz(self, npz_path):
        print(f"[dataset] Loading npz from {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        available_keys = list(data.keys())
        print(f"[dataset] npz keys: {available_keys}")

        self.text_feats = self._find_key(data, self.TEXT_KEYS)
        self.audio_feats = self._find_key(data, self.AUDIO_KEYS)
        self.visual_feats = self._find_key(data, self.VISUAL_KEYS)
        self.clip_text_feats = self._find_key(data, self.CLIP_TEXT_KEYS)
        self.clip_image_feats = self._find_key(data, self.CLIP_IMAGE_KEYS)
        self.labels = self._find_key(data, self.LABEL_KEYS)

        self.has_clip = (self.clip_text_feats is not None and
                         self.clip_image_feats is not None)

        if self.labels is None:
            raise ValueError(f"Cannot find labels. Available keys: {available_keys}")

        self._detect_feature_dims()

    def _find_key(self, data_dict, key_candidates):
        for key in key_candidates:
            if key in data_dict:
                return data_dict[key]
        return None

    def _find_key_in_dict(self, data_dict, key_candidates):
        for key in key_candidates:
            if key in data_dict:
                val = data_dict[key]
                if isinstance(val, np.ndarray):
                    return val
                elif isinstance(val, list):
                    return val  
                elif isinstance(val, torch.Tensor):
                    return val.numpy()
                else:
                    return np.array(val)
        return None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        
        result = {'label': torch.tensor(self.labels[idx]).long()}

        if self.text_feats is not None:
            text = self.text_feats[idx]
            if isinstance(text, np.ndarray):
                text = torch.from_numpy(text).float()
            elif isinstance(text, list):
                text = torch.tensor(text).float()
            text = self._pad_or_truncate(text, self.max_text_len)
            result['text_feat'] = text
        else:
            result['text_feat'] = torch.zeros(self.max_text_len, self.text_dim)

        if self.audio_feats is not None:
            audio = self.audio_feats[idx]
            if isinstance(audio, np.ndarray):
                audio = torch.from_numpy(audio).float()
            elif isinstance(audio, list):
                audio = torch.tensor(audio).float()
            audio = self._pad_or_truncate(audio, self.max_audio_len)
            result['audio_feat'] = audio
        else:
            result['audio_feat'] = torch.zeros(self.max_audio_len, self.audio_dim)

        if self.visual_feats is not None:
            visual = self.visual_feats[idx]
            if isinstance(visual, np.ndarray):
                visual = torch.from_numpy(visual).float()
            elif isinstance(visual, list):
                visual = torch.tensor(visual).float()
            visual = self._pad_or_truncate(visual, self.max_visual_len)
            result['visual_feat'] = visual
        else:
            result['visual_feat'] = torch.zeros(self.max_visual_len, self.visual_dim)

        if self.clip_text_feats is not None:
            clip_txt = self.clip_text_feats[idx]
            if isinstance(clip_txt, np.ndarray):
                clip_txt = torch.from_numpy(clip_txt).float()
            result['clip_text'] = clip_txt
        else:
            result['clip_text'] = torch.zeros(512)  

        if self.clip_image_feats is not None:
            clip_img = self.clip_image_feats[idx]
            if isinstance(clip_img, np.ndarray):
                clip_img = torch.from_numpy(clip_img).float()
            result['clip_image'] = clip_img
        else:
            result['clip_image'] = torch.zeros(512)

        return result

    def _pad_or_truncate(self, feat, max_len):

        if feat.dim() == 1:
           
            feat = feat.unsqueeze(0).expand(max_len, -1)
            return feat
        elif feat.dim() == 2:
            
            seq_len, feat_dim = feat.shape
            if seq_len > max_len:
                return feat[:max_len]
            elif seq_len < max_len:
                padding = torch.zeros(max_len - seq_len, feat_dim)
                return torch.cat([feat, padding], dim=0)
            else:
                return feat
        elif feat.dim() == 3:
           
            print(f"[dataset] Warning: 3D feature {feat.shape}, taking first slice")
            return self._pad_or_truncate(feat[0], max_len)
        else:
            raise ValueError(f"Unexpected feature dimension: {feat.dim()}, shape={feat.shape}")

    def get_feature_dims(self):
        
        return {
            'text_dim': self.text_dim,
            'audio_dim': self.audio_dim,
            'visual_dim': self.visual_dim,
        }


def create_dataloaders(data_root, dataset_name, batch_size, num_workers=0,
                       num_classes=2, max_text_len=50, max_audio_len=500,
                       max_visual_len=50):
    
    dir_map = {
        'MOSI': 'MOSI',
        'MOSEI': 'MOSEI',
        'SIMS': 'CH-SIMS',
    }
    data_dir = os.path.join(data_root, dir_map.get(dataset_name, dataset_name))

    splits = ['train', 'val', 'test']

    if dataset_name == 'SIMS':
        splits = ['train', 'dev', 'test']

    loaders = []
    feat_dims = None
    for split in splits:
        dataset = MultimodalDataset(
            data_dir, split=split,
            dataset_name=dataset_name,
            max_text_len=max_text_len,
            max_audio_len=max_audio_len,
            max_visual_len=max_visual_len,
            num_classes=num_classes
        )

        if feat_dims is None:
            feat_dims = dataset.get_feature_dims()

        shuffle = (split == 'train')
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == 'train')
        )
        loaders.append(loader)

    return loaders[0], loaders[1], loaders[2], feat_dims


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--dataset_name', type=str, default=None)
    args = parser.parse_args()

    dataset = MultimodalDataset(args.data_dir, split=args.split,
                                dataset_name=args.dataset_name)

    print(f"Total samples: {len(dataset)}")
    print(f"Feature dims: {dataset.get_feature_dims()}")
    print(f"has_clip: {dataset.has_clip}")
    print(f"is_variable_length: {dataset.is_variable_length}")

    sample = dataset[0]
    for key, val in sample.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
