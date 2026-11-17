"""Explicit training-input allowlist. Evaluation truth and goal IDs never escape here."""
import json
from pathlib import Path
import cv2
import numpy as np


class EpisodeSamples:
    def __init__(self, directory):
        self.path = Path(directory)
        metadata = json.loads((self.path/'metadata.json').read_text())
        if not metadata.get('success') or metadata['mode'] != 'teacher':
            raise ValueError('Training requires a successful teacher episode')
        self.language = metadata['language']
        with np.load(self.path/'steps.npz') as archive:
            self.steps = {key: archive[key] for key in
                          ('frame_index', 'qg_actual', 'action', 'action_mask')}

    def __len__(self):
        return len(self.steps['frame_index'])

    def __getitem__(self, index):
        frame = int(self.steps['frame_index'][index])
        bgr = cv2.imread(str(self.path/'rgb'/f'{frame:06d}.png'))
        if bgr is None:
            raise FileNotFoundError(f'Missing RGB frame {frame}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        side = max(h, w)
        top, left = (side-h)//2, (side-w)//2
        rgb = cv2.copyMakeBorder(rgb, top, side-h-top, left, side-w-left,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
        return dict(rgb=rgb.transpose(2, 0, 1), language=self.language,
                    qg_actual=self.steps['qg_actual'][index].astype(np.float32),
                    action=self.steps['action'][index].astype(np.float32),
                    action_mask=self.steps['action_mask'][index].copy())
