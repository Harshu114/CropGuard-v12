"""Guards for the v12 ImageNet input normalisation.

The defect this fixes was invisible because there was no test that asked what
preprocessing the pretrained stem actually receives. These tests assert the four
things that must hold for the fix to be real:

  1. the constants equal timm's own fasternet_t0 pretrained_cfg (not a comment);
  2. the layer is exactly (x - mean) / std, and it is a no-op when disabled;
  3. enabling it does not change the state_dict keys, so pre-v12 checkpoints
     still load with strict=True and old numbers stay reproducible;
  4. the canonical model and the serving copy produce the same logits with
     normalisation ON (the drift that made the API unloadable in the past).

Run directly:  python3 tests/test_imagenet_norm.py
Or under pytest.
"""
import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.architecture.backbone import (  # noqa: E402
    IMAGENET_MEAN, IMAGENET_STD, INPUT_NORM_IMAGENET, INPUT_NORM_RAW,
    ImageNetNorm, model_input_norm)

NC = 8


def _serving_v7():
    path = os.path.join(ROOT, "app", "api", "model_v7_serving.py")
    spec = importlib.util.spec_from_file_location("cg_serving_v7", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constants_match_timm_pretrained_cfg():
    timm = pytest.importorskip("timm")
    ref = timm.create_model("fasternet_t0", pretrained=False,
                            features_only=True, out_indices=(0, 1, 2, 3))
    cfg = ref.pretrained_cfg
    assert tuple(float(v) for v in cfg["mean"]) == pytest.approx(IMAGENET_MEAN)
    assert tuple(float(v) for v in cfg["std"]) == pytest.approx(IMAGENET_STD)


def test_normalisation_is_exactly_mean_std():
    norm = ImageNetNorm()
    px = torch.tensor([[0.0], [1.0], [114.0 / 255.0]]).view(1, 3, 1, 1)
    got = norm(px)
    want = (px - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / \
           torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    assert torch.allclose(got, want, atol=1e-7)
    # gray-114 padding (channel 2) must land near the ImageNet mean, i.e. in
    # distribution; black and white must sit far outside it, as in real inputs
    assert abs(float(got[0, 2, 0, 0])) < 0.2
    assert float(got[0, 0, 0, 0]) < -2.0 and float(got[0, 1, 0, 0]) > 2.0


def test_disabled_is_identity_and_enabled_keeps_state_dict_keys():
    from model.architecture.v7_model import CropGuardMultiTaskV7
    on = CropGuardMultiTaskV7(nc=NC, pretrained=False, imagenet_norm=True)
    off = CropGuardMultiTaskV7(nc=NC, pretrained=False, imagenet_norm=False)
    assert on.input_norm == INPUT_NORM_IMAGENET
    assert off.input_norm == INPUT_NORM_RAW
    assert isinstance(on.backbone.norm, ImageNetNorm)
    assert isinstance(off.backbone.norm, torch.nn.Identity)
    x = torch.rand(1, 3, 64, 64)
    assert torch.equal(off.backbone.norm(x), x)
    assert set(on.state_dict()) == set(off.state_dict())
    # and an old checkpoint's state_dict loads into the new model, strict
    on.load_state_dict(off.state_dict(), strict=True)


def test_checkpoint_marker_round_trip():
    assert model_input_norm({"input_norm": INPUT_NORM_IMAGENET}) == INPUT_NORM_IMAGENET
    assert model_input_norm({"input_norm": INPUT_NORM_RAW}) == INPUT_NORM_RAW
    assert model_input_norm({}) == INPUT_NORM_RAW           # pre-v12 checkpoint
    assert model_input_norm({"args": {"input_norm": INPUT_NORM_IMAGENET}}) \
        == INPUT_NORM_IMAGENET
    assert model_input_norm({"model": {}}) == INPUT_NORM_RAW


def test_canonical_and_serving_agree_with_norm_on():
    from model.architecture.v7_model import CropGuardMultiTaskV7 as Canonical
    Serving = _serving_v7().CropGuardMultiTaskV7
    torch.manual_seed(0)
    canon = Canonical(nc=NC, pretrained=False, imagenet_norm=True).eval()
    serving = Serving(nc=NC, pretrained=False, imagenet_norm=True).eval()
    serving.load_state_dict(canon.state_dict(), strict=True)
    x = torch.rand(2, 3, 320, 320)
    with torch.no_grad():
        a = canon(x, active_tasks={"cls", "seg"})
        b = serving(x, active_tasks={"cls", "seg"})
    assert torch.allclose(a["cls_logits"], b["cls_logits"], atol=1e-5)
    assert torch.allclose(a["seg_logits"], b["seg_logits"], atol=1e-5)
    # normalisation must actually change the input the stem sees
    assert not torch.allclose(canon.backbone.norm(x), x)


def test_onnx_export_carries_the_normalisation(tmp_path):
    """The phone graph must apply the same preprocessing with no app change.

    Same [0,1] input tensor, two checkpoints: the v12 graph (marker
    "imagenet") must literally contain the mean/std Sub/Div before the stem conv
    and match its PyTorch model; the pre-v12 graph (no marker) must contain
    neither, i.e. it keeps exporting the old raw-[0,1] contract.
    """
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import numpy_helper
    from model.training.export_v11_mobile import MobileWrapper, load
    from model.architecture.v7_model import CropGuardMultiTaskV7

    torch.manual_seed(0)
    base = CropGuardMultiTaskV7(nc=NC, pretrained=False, imagenet_norm=True)
    sd = base.state_dict()
    paths = {}
    for tag, marker in (("v12", INPUT_NORM_IMAGENET), ("legacy", None)):
        ck = {"model": sd, "epoch": 0}
        if marker:
            ck["input_norm"] = marker
        p = tmp_path / f"{tag}.pt"
        torch.save(ck, p)
        paths[tag] = p

    outs = {}
    for tag, p in paths.items():
        model, ck = load(str(p))
        assert model.input_norm == (INPUT_NORM_IMAGENET if tag == "v12"
                                    else INPUT_NORM_RAW)
        wrap = MobileWrapper(model).eval()
        onnx_p = tmp_path / f"{tag}.onnx"
        x = torch.rand(1, 3, 320, 320)
        torch.onnx.export(wrap, x, str(onnx_p), input_names=["image"],
                          output_names=["cls_logits", "seg_logits"],
                          opset_version=17, dynamo=False,
                          do_constant_folding=True)
        sess = ort.InferenceSession(str(onnx_p),
                                    providers=["CPUExecutionProvider"])
        o_cls, o_seg = sess.run(None, {"image": x.numpy().astype("float32")})
        with torch.no_grad():
            t_cls, t_seg = wrap(x)
        assert abs(o_cls - t_cls.numpy()).max() < 1e-4
        assert abs(o_seg - t_seg.numpy()).max() < 1e-3
        outs[tag] = (o_cls, str(onnx_p))

    def _has_constants(path):
        g = onnx.load(path).graph
        vals = []
        for init in g.initializer:
            vals.append(numpy_helper.to_array(init).reshape(-1))
        for n in g.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        vals.append(numpy_helper.to_array(a.t).reshape(-1))
        blob = torch.cat([torch.as_tensor(v.copy(), dtype=torch.float64) for v in vals]) \
            if vals else torch.zeros(0, dtype=torch.float64)
        m_ok = all(bool(torch.isclose(blob, torch.tensor(v, dtype=torch.float64),
                                     atol=1e-5).any()) for v in IMAGENET_MEAN)
        s_ok = all(bool(torch.isclose(blob, torch.tensor(v, dtype=torch.float64),
                                     atol=1e-5).any()) for v in IMAGENET_STD)
        return m_ok and s_ok

    assert _has_constants(outs["v12"][1]), \
        "v12 ONNX graph has no ImageNet mean/std constants -- the phone would "
    assert not _has_constants(outs["legacy"][1]), \
        "pre-v12 ONNX graph unexpectedly gained normalisation constants"


def test_app_api_model_server_reads_the_marker():
    """The served path must not hardcode raw [0,1] any more."""
    src = open(os.path.join(ROOT, "app", "api", "model_server.py")).read()
    assert "model_input_norm(ck)" in src, (
        "model_server.py builds CropGuardMultiTaskV7 without honouring the "
        "checkpoint's input_norm marker")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
