# External model and data attribution

The real-footage preset uses pretrained models published by HichTala/DRAW2:

- Source: https://github.com/HichTala/draw2
- Model distribution: https://huggingface.co/HichTala/draw2
- Pinned model revision: `e3baf58de77c0f98c655d64ca37b65ef2a89a386`.
- The model card identifies the license as AGPL-3.0. The upstream AGPL text is preserved in `third_party/DRAW2-LICENSE.txt`.
- Files and SHA-256 hashes are recorded in `validation/draw2_assets.json`. The detector, classifier, and label vocabulary are fetched by `prepare_demo.py`, kept under ignored `data/`, and are not embedded in this Git repository.

DRAW2 supplies the oriented YOLO detector and quantized ViT classifier. We did not train those models. This branch supplies the integration, reference descriptor search, geometric verification, conservative crop consensus, GUI association, setup, and evaluation code. The earlier experimental local fine-tuning checkpoint is not used by this preset.

Card names, effects, restriction snapshots, and reference artwork are fetched from the YGOPRODeck API: https://ygoprodeck.com/api-guide/ . The prepared metadata includes its source URL, preparation time, and hashes. Artwork and card properties remain attributable to their respective owners. Metadata availability and classifier vocabulary size are not accuracy claims.

Validation recordings are linked in `validation/demo_validation_labels.json`. Source video files and model binaries are not committed. Annotated diagnostics are analysis outputs; they are not a redistributable training dataset. Upstream model training overlap with these public recordings is unknown.
