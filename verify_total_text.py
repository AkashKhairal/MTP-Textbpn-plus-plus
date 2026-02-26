import os
import sys

# Add the current directory to sys.path to import dataset
sys.path.append(os.getcwd())

from dataset.Total_Text import TotalText
from util.augmentation import Augmentation

def verify():
    means = (0.485, 0.456, 0.406)
    stds = (0.229, 0.224, 0.225)
    transform = Augmentation(size=640, mean=means, std=stds)

    data_root = 'data/Total-Text'
    print(f"Verifying dataset at {data_root}...")
    
    if not os.path.exists(data_root):
        print(f"Error: {data_root} does not exist.")
        return

    try:
        trainset = TotalText(
            data_root=data_root,
            ignore_list=None,
            is_training=True,
            transform=transform
        )
        print(f"Dataset length: {len(trainset)}")
        if len(trainset) > 0:
            print("Attempting to load the first item...")
            item = trainset[0]
            print("Successfully loaded the first item!")
        else:
            print("Warning: Dataset is empty.")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify()
