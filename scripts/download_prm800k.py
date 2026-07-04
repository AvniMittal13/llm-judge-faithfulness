from pathlib import Path
from datasets import load_dataset, load_from_disk

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / 'hf_cache'
DATA_PATH = ROOT / 'data' / 'prm800k_train'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_prm800k(split='train', data_path=DATA_PATH):
    if data_path.exists():
        print(f'Loading cached split from {data_path}')
        return load_from_disk(str(data_path))
    print(f'Downloading {split} split and caching to {data_path}')
    ds = load_dataset('trl-lib/prm800k', split=split, cache_dir=str(CACHE_DIR))
    ds.save_to_disk(str(data_path))
    return ds

ds = get_prm800k()
ds
