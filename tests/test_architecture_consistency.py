"""Guard against drift between the canonical architecture and the serving copy.

`app/api/model.py` is a vendored copy of `model/architecture/model.py` because the
API runs as a script and is containerised with `app/api` as its Docker build
context, so the repo-root `model/` package is not importable there. That
duplication is deliberate, but it is also exactly the failure mode that broke this
project: the serving copy had drifted into describing a GUM module and task
adapters that were never trained, so the API could not load its own checkpoint.

This test fails the moment the two definitions disagree, so drift cannot be
committed silently.

Run directly:  python3 tests/test_architecture_consistency.py
Or under pytest.
"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CKPT = os.path.join(ROOT, "app", "api", "cropguard_model_v5.pt")
NC = 11


def _load_serving():
    """Import app/api/model.py by path (it is not part of a package)."""
    path = os.path.join(ROOT, "app", "api", "model.py")
    spec = importlib.util.spec_from_file_location("cropguard_serving_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canonical():
    from model.architecture.model import CropGuardMultiTask
    return CropGuardMultiTask


def test_serving_and_canonical_have_identical_state_dicts():
    serving = _load_serving().CropGuardMultiTask(nc=NC, pretrained=False)
    canonical = _canonical()(nc=NC, pretrained=False)
    a, b = serving.state_dict(), canonical.state_dict()

    assert set(a) == set(b), (
        "key sets differ\n"
        f"  only in serving:   {sorted(set(a) - set(b))[:8]}\n"
        f"  only in canonical: {sorted(set(b) - set(a))[:8]}")
    bad = {k for k in a if a[k].shape != b[k].shape}
    assert not bad, f"shape mismatches: {sorted(bad)[:8]}"


def test_shipped_checkpoint_loads_strictly_into_both():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    if not hasattr(sd, "keys"):
        sd = sd.get("state_dict", sd)

    serving = _load_serving().CropGuardMultiTask(nc=NC, pretrained=False)
    canonical = _canonical()(nc=NC, pretrained=False)
    # strict=True is the point: a stale/partial load must fail loudly here rather
    # than produce plausible-looking garbage at request time.
    serving.load_state_dict(sd, strict=True)
    canonical.load_state_dict(sd, strict=True)

    assert len(sd) == 292, f"expected the v5 checkpoint to have 292 tensors, got {len(sd)}"
    n = sum(p.numel() for p in serving.parameters()) / 1e6
    assert 2.5 < n < 2.8, f"unexpected parameter count {n:.2f}M (MODEL_MANIFEST says 2.63M)"


def test_forward_agrees_between_the_two_copies():
    """Same input -> same outputs, proving the duplication is behaviourally inert."""
    torch.manual_seed(0)
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    if not hasattr(sd, "keys"):
        sd = sd.get("state_dict", sd)

    serving = _load_serving().CropGuardMultiTask(nc=NC, pretrained=False).eval()
    canonical = _canonical()(nc=NC, pretrained=False).eval()
    serving.load_state_dict(sd, strict=True)
    canonical.load_state_dict(sd, strict=True)

    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        o1 = serving(x, with_severity=True)
        o2 = canonical(x, with_severity=True)

    assert set(o1) == set(o2), f"output keys differ: {sorted(o1)} vs {sorted(o2)}"
    for k in ("det_cls", "det_box", "cls_logits", "seg_logits", "sev_cont", "sev_ord"):
        assert torch.allclose(o1[k], o2[k], atol=1e-5), f"output {k!r} diverges"
    # anchors are deterministic constants derived from the feature-map sizes
    assert torch.allclose(o1["anchors"], o2["anchors"], atol=1e-5)
    assert o1["anchors"].shape == (2100, 3)


def _equivalent(a, b):
    """The predicate the drift guard actually relies on: same names AND shapes.

    Checking key names alone is not enough. Changing the class count, for
    instance, leaves every parameter *name* identical and only changes the shape
    of two output layers -- a names-only comparison would report "no drift" for a
    genuinely different model.
    """
    if set(a) != set(b):
        return False
    return all(a[k].shape == b[k].shape for k in a)


def test_the_check_can_actually_fail():
    """A guard that cannot fail is worthless, so prove this one detects a change.

    Building the serving copy with the wrong class count must be reported as
    different, or the comparison in the tests above is vacuous.
    """
    serving = _load_serving().CropGuardMultiTask(nc=NC, pretrained=False)
    canonical = _canonical()(nc=NC, pretrained=False)
    wrong = _load_serving().CropGuardMultiTask(nc=NC - 1, pretrained=False)

    a, b, c = serving.state_dict(), canonical.state_dict(), wrong.state_dict()
    assert _equivalent(a, b), "the two real copies should match"
    # names are identical here -- only shapes differ, which is exactly the
    # failure mode a names-only guard would miss.
    assert set(a) == set(c)
    assert not _equivalent(a, c), "nc change was not detected -- guard is vacuous"


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:  # noqa: BLE001 - report, don't mask
            failed += 1
            print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
