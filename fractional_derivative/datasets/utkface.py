import os
from typing import List

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


class UTKFaceRegression(Dataset):
    def __init__(self, files: List[str], transforms=None):
        self._files = files
        self.transform = transforms
        self.__process_dataset()

    def __process_dataset(self):
        sample_files = []
        sample_labels = []

        for file in self._files:
            _, file_name = os.path.split(file)
            age = float(file_name.split('_')[0])  # type: ignore
            # we are using same data range as
            # xel Berg, Magnus Oskarsson, and Mark O’Connor. Deep ordinal regression with label diversity. 2020.
            if not 21 <= age <= 60:
                continue
            sample_files.append(file)
            sample_labels.append(age)

        self._samples = sample_files
        self._labels = sample_labels

    def __len__(self):
        assert len(self._samples) == len(self._labels)
        return len(self._samples)

    def __getitem__(self, index: int):
        sample, label = self._samples[index], self._labels[index]
        sample = Image.open(sample)

        if self.transform:
            sample = self.transform(sample)

        return sample, label

    def get_split(self, test_size: float, test_transforms=None):
        train, test = train_test_split(self._samples, test_size=test_size, stratify=self._labels, shuffle=True)
        return UTKFaceRegression(train, self.transform), UTKFaceRegression(test, test_transforms)
