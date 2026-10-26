import os
import torch
import torch.nn as nn
import timm

# Strides for the three levels we expose: C3 @ /8, C4 @ /16, C5 @ /32.
# These feed the neck, and their channel counts are read from timm at runtime
# (fasternet_t0 -> [80, 160, 320]).
_LEVEL_INDICES = (1, 2, 3)
_STRIDES = (8, 16, 32)

# --------------------------------------------------------------- input norm --
# timm's fasternet_t0 was pretrained on ImageNet-normalised inputs. Until v12 the
# datasets fed raw [0,1] pixels (TF.to_tensor only), so every pretrained weight
# was evaluated on an input with the wrong offset and ~4x too small a scale.
# These are the constants from timm's fasternet_t0 pretrained_cfg; the v12
# pre-flight gate asserts they match timm at runtime rather than trusting this
# comment.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Input contracts a checkpoint can be trained under. "raw01" is EVERY checkpoint
# produced before v12 (raw [0,1] in, no mean/std); "imagenet" is v12 onwards.
INPUT_NORM_RAW = "raw01"
INPUT_NORM_IMAGENET = "imagenet"


class ImageNetNorm(nn.Module):
    """Fixed (non-learnable) per-channel ImageNet normalisation.

    Applied INSIDE the model, at the backbone input, for one reason: the input
    contract then travels with the weights. Training, validation, ONNX export,
    the server and the phone all feed the same [0,1] uint8-derived tensor they
    always did, and the four call sites cannot drift apart (the failure mode
    that made MobileNetV4-S read 0.5286 in the v10 sweep).

    The buffers are non-persistent, so state_dicts are byte-identical to the
    pre-v12 ones: an old checkpoint still loads with strict=True, and it is the
    checkpoint's `input_norm` marker -- not the code -- that decides whether
    this module is active (see model_input_norm).

    No parameters, and the Sub/Div are constant-folded at export; measured
    cost is <0.001 GMACs at 320x320 and 0 params, so it does not move the
    deployability budget.
    """

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1),
                             persistent=False)

    def forward(self, x):
        # Match the incoming dtype so AMP autocast does not silently promote the
        # first activation to fp32 (that would double the stem's memory traffic
        # for no accuracy reason).
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

    def extra_repr(self):
        return (f"mean={tuple(round(float(v), 3) for v in self.mean.flatten())}, "
                f"std={tuple(round(float(v), 3) for v in self.std.flatten())}")


def model_input_norm(ckpt):
    """Read the input-preprocessing contract recorded in a checkpoint.

    Checkpoints written before v12 carry no marker: they were trained on raw
    [0,1] and MUST keep being evaluated that way, otherwise every archived
    number becomes irreproducible (and every OLD-vs-NEW comparison silently
    compares two different preprocessings). New training scripts write
    `input_norm` into the checkpoint dict; absent/unknown means raw01.
    """
    if isinstance(ckpt, dict):
        tag = ckpt.get("input_norm")
        if tag is None and isinstance(ckpt.get("args"), dict):
            tag = ckpt["args"].get("input_norm")
        if tag == INPUT_NORM_IMAGENET:
            return INPUT_NORM_IMAGENET
    return INPUT_NORM_RAW


# v7: an extra stride-4 level for the segmentation skip connection.
# out_indices (0, 1, 2, 3) on fasternet_t0 yields [40, 80, 160, 320];
# v7 takes the extra C2 (stride 4, 40ch) and feeds it to BilinearDecoder.skip
# so small lesions survive upsampling. v5 keeps (1, 2, 3).
_LEVEL_INDICES_V7 = (0, 1, 2, 3)
_STRIDES_V7 = (4, 8, 16, 32)


class Backbone(nn.Module):
    """fasternet_t0 feature pyramid: C3 @ /8 (80ch), C4 @ /16 (160ch), C5 @ /32 (320ch).

    Emits exactly THREE feature maps for v5. This matters: the neck builds one
    input projection per level from `channels`, and the multi-task model unpacks
    `c3, c4, c5 = backbone(x)`. Requesting `out_indices=(0, 1, 2, 3)` (as the
    first version of this file did) yields FOUR maps [40, 80, 160, 320] and the
    unpack raises, while the offline fallback below used `(1, 2, 3)` -> the two
    code paths disagreed on arity. v7 asks for (0, 1, 2, 3) on purpose and
    unpacks four.

    pretrained weights: a DOWNLOAD FAILURE IS A HARD ERROR by default. The old
    silent fallback to random init meant a Kaggle run with Internet off could
    train a 30-epoch model on random features and report normal-looking losses,
    wasting the whole budget. Pass allow_random=True to opt out explicitly
    (smoke tests only).
    """

    def __init__(self, pretrained: bool = True, levels=_LEVEL_INDICES,
                 allow_random: bool = False, imagenet_norm: bool = False):
        super().__init__()
        # Default OFF so every pre-v12 checkpoint keeps its exact semantics; the
        # v12 drivers pass imagenet_norm=True and record the contract in the
        # checkpoint (see model_input_norm).
        self.input_norm = (INPUT_NORM_IMAGENET if imagenet_norm
                           else INPUT_NORM_RAW)
        self.norm = ImageNetNorm() if imagenet_norm else nn.Identity()
        # Check for local offline pretrained weights
        local_weights = None
        for p in [
            "/kaggle/input/cropguard-kd-code/weights/fasternet_t0.safetensors",
            "/kaggle/input/datasets/harshuu114/cropguard-kd-code/weights/fasternet_t0.safetensors",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "../weights/fasternet_t0.safetensors"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights/fasternet_t0.safetensors"),
        ]:
            if os.path.exists(p):
                local_weights = p
                break

        if pretrained and local_weights:
            try:
                from safetensors.torch import load_file
                self.net = timm.create_model(
                    "fasternet_t0", pretrained=False, features_only=True,
                    out_indices=levels,
                )
                raw_sd = load_file(local_weights)
                # Remap classifier checkpoint keys (stages.<idx> -> stages_<idx>) for features_only wrapper
                remapped = {}
                for k, v in raw_sd.items():
                    new_k = k
                    for i in range(4):
                        if k.startswith(f"stages.{i}."):
                            new_k = f"stages_{i}." + k[len(f"stages.{i}."): ]
                            break
                    remapped[new_k] = v
                incomp = self.net.load_state_dict(remapped, strict=False)
                assert len(incomp.missing_keys) == 0, f"Unexpected missing keys: {incomp.missing_keys}"
                print(f"[Backbone] Successfully loaded 100% pretrained fasternet_t0 weights offline from {local_weights} (0 missing keys)")
            except Exception as e_off:
                print(f"[Backbone] Offline load failed ({e_off}), falling back to timm...")
                self.net = None
        else:
            self.net = None

        if self.net is None:
            try:
                self.net = timm.create_model(
                    "fasternet_t0", pretrained=pretrained, features_only=True,
                    out_indices=levels,
                )
            except Exception as e:  # HF Hub unreachable (e.g. Kaggle with Internet off)
                if not pretrained or not allow_random:
                    raise RuntimeError(
                        f"fasternet_t0 pretrained weights unavailable ({e}). "
                        "Pre-download them and attach as a Kaggle dataset, or pass "
                        "allow_random=True to train from random init (not advised)."
                    ) from e
                print(f"[Backbone] pretrained download failed ({e}); "
                      "falling back to random init (allow_random=True)")
                # Same out_indices as the primary path -- only the weights change.
                self.net = timm.create_model(
                    "fasternet_t0", pretrained=False, features_only=True,
                    out_indices=levels,
                )
        self.channels = self.net.feature_info.channels()  # v5 [80,160,320]

    def forward(self, x):
        return self.net(self.norm(x))  # v5: [C3,C4,C5];  v7: [C2,C3,C4,C5]
