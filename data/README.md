# Data

CelebA is not redistributed. Download the aligned and cropped images
(`img_align_celeba.zip`) from the
[CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and extract
them to `data/img_align_celeba/`. Then build the paired datasets:

```bash
python data/build_rotation_celeba.py     # data/celeba_rotation: faces rotated by 80-100 degrees
python data/build_inpainting_celeba.py   # data/celeba_inpainted: faces with a masked rectangle
```

Each builder crops the faces to a square, resizes them to 128x128, and writes the
input (`trainA`, `valA`), the ground truth (`trainB`, `valB`) and the side-by-side
pairs (`train`, `val`) used by the paired models; the last 30,000 images form the
validation set. `make_dataset_aligned.py --dataset-path DIR` rebuilds the pairs
from `trainA`/`trainB` and `valA`/`valB`.

Reference: Z. Liu, P. Luo, X. Wang and X. Tang, "Deep Learning Face Attributes in
the Wild," ICCV 2015.
