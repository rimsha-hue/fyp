"""Stage 8: V-JEPA 2 (frozen ViT-L encoder) + the authors' attentive probe, on our RGB clips.

Credit: M. Assran, A. Bardes, D. Fan, Q. Garrido, R. Howes, M. Komeili, M. Muckley, A. Rizvi, C. Roberts,
K. Sinha, A. Zholus, et al. (Meta FAIR), "V-JEPA 2: Self-Supervised Video Models Enable Understanding,
Prediction and Planning", arXiv:2506.09985, 2025. Code: https://github.com/facebookresearch/vjepa2
(commit 204698b). Weights: Hugging Face facebook/vjepa2-vitl-fpc64-256.

Files taken from that repository (MIT License, reproduced below):
- video/*.py: src/datasets/utils/video/{functional,randaugment,randerase,transforms,volume_transforms}.py,
  verbatim except two import paths;
- probe.py: src/models/attentive_pooler.py (AttentivePooler, AttentiveClassifier) with the blocks it uses
  from src/models/utils/modules.py and trunc_normal_ from src/utils/tensors.py, and the LR / WD schedules
  from evals/video_classification_frozen/eval.py;
- data.py: the frame-index sampling of src/datasets/video_dataset.py (loadvideo_decord) and the
  transforms of evals/video_classification_frozen/utils.py and eval.py (make_dataloader settings).

MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
