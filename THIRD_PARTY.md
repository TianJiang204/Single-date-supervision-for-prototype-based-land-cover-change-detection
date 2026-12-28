# Third-party code, models and datasets

The source-derived adaptation functions in this package come from the authors' implementation. No SAM, DINOv2, OpenDPR or SCL repository, backbone checkpoint, visual support bank, or dataset image is copied into this package.

The audited upstream source identities used in the research were:

- OpenDPR: https://github.com/guoqi2002/OpenDPR, commit `bdf12a3d3e5adccd4e2c166a0c3a5d9f5a19c313`.
- SCL: https://github.com/Kane-Du/scl-cd, commit `f4e54b2ddcd27b03fc6972bc9de30eed41de6bff`.

The method uses frozen SAM ViT-H proposals and DINOv2 ViT-B/14 features. Obtain any source and pretrained weights from the original providers and observe their respective terms. An external asset's license is separate from the license of this task implementation. Our supervised editing method is inspired by SCL; it does not require or redistribute the SCL trained checkpoint or a generative image model.

Training uses xBD pre-disaster imagery and OpenEarthMap. Evaluation uses LEVIR-CD, LEVIR-CD+, WHU-CD, Hi-UCD-mini, and SECOND. Obtain datasets from their original providers and comply with their access and redistribution terms. Public dataset availability does not grant a blanket permission to reupload imagery, labels, caches, supports, or derivative archives.

The cached-feature runtime depends on PyTorch, NumPy and OpenCV. They are installed as dependencies, not vendored here. Cite the associated method papers and dataset publications in downstream research.
