# v12 — ImageNet input normalisation (Stage 0a)

**One variable versus v11.** Everything else (corpus, splits, augmentation, loss,
sampler, EMA, LR, 120 epochs, checkpoint selection) is inherited unchanged from
`kaggle/v11/cropguard-v11-train.py`.

## The change

Until v11 the datasets fed raw `[0,1]` pixels (`TF.to_tensor` only) into
timm's ImageNet-pretrained `fasternet_t0`. The pretrained stem therefore saw
inputs with the wrong offset and ~4x too small a scale.

v12 adds the ImageNet mean/std as a **fixed, non-learnable layer inside
`Backbone`** (`model/architecture/backbone.py`), not as a dataset change:

* training, validation, ONNX export, the server and the phone keep feeding the
  same `[0,1]` tensor — no call site can normalise while another does not;
* the buffers are **non-persistent**, so `state_dict` keys are unchanged and
  every pre-v12 checkpoint still loads with `strict=True`;
* each checkpoint records `input_norm` (`"imagenet"` here; absent = `"raw01"`),
  and the evaluators build the model from that marker, so OLD-vs-NEW arms are
  compared like-for-like;
* cost: 0 parameters, <0.001 GMACs (Sub/Div constant-folded into the ONNX graph).

Verified locally, before any GPU time: `tests/test_imagenet_norm.py` (7 tests)
asserts the constants match `timm`'s own `pretrained_cfg`, the arithmetic is
exactly `(x-mean)/std`, the state_dict keys are unchanged, the canonical and
serving copies agree, and the exported ONNX graph contains the mean/std
constants (and the pre-v12 graph does not).

## How to run

The v12 code lives in its own dataset so re-running the v11 kernel keeps
importing the exact code its published numbers came from.

**Ownership note (2026-10-24).** The v12 run executes under
`harshalnandeshwar`, because `ganrajlongadge` had both GPU sessions occupied and
10.4 h of quota left, while `harshalnandeshwar` was idle. The four private
datasets were therefore republished under `harshalnandeshwar` with the same
slugs (`cropguard-v12-code`, `cropguard-v7-diagnostics-input`,
`cropguard-v9-filled-masks`, `cropguard-plantdoc-tomato-train`). The *contents*
are byte-identical copies of the `ganrajlongadge` originals; only the owner
differs. v11 and everything before it stay reproducible under the original
owner.

```bash
# 1. stage + publish the v12 code dataset (only when code changes)
bash kaggle/build_code_dataset.sh /tmp/v12code \
     harshalnandeshwar/cropguard-v12-code "CropGuard V12 Code"
kaggle datasets version -p /tmp/v12code --dir-mode zip -m "v12 code refresh"

# 2. 1-epoch smoke on the real corpus (~6 min): gates + 1 epoch + marker check
kaggle kernels push -p kaggle/v12-smoke

# 3. the experiment: 3 seeds sequentially, each into /kaggle/working/seed_<s>
kaggle kernels push -p kaggle/v12-seeds
```

The wrappers discover every mount by marker file (`v12_driver.py`,
`data/images/train`, `masks_lesion/train` + `masks_leaf/train` without
`images/train`, `manifest.csv`) and pass the roots through the driver's
`V8_CODE_ROOT` / `V8_INPUT_ROOT` / `V9_FILLED_ROOT` / `V11_PD_ROOT` overrides,
so changing owner or mount layout does not need a code change. Kaggle allows 2
concurrent GPU sessions; a push fails with `Maximum batch GPU session count of
2 reached` while two are live.

## Artifacts (per seed)

`config.json`, `stage0_summary.json` (including the input-norm gate),
`stage1_memorize.json`, `stage2_training.json`, `stage_summary.json`,
`best_v12_raw.pt` / `best_v12_ema.pt` / `last_v12.pt`, `v12_train_log.csv`.
`all_seeds.json` summarises all three.

Smoke evidence (2026-10-24, T4): all Stage-0 gates passed on the real corpus
(sha256, geometry, pretrained, input-norm, label audit 683/151/140; mask-fill
fingerprint 20.4x), the memorization gate reached lesion IoU 0.889 at step 500
(threshold 0.5), and the saved checkpoint carries `input_norm=imagenet` with no
normalisation tensors in its `state_dict`.

## Analysis protocol (pre-registered)

1. Report mean ± sample SD over the 3 seeds for every metric.
2. A gain counts only if the seed-mean gain exceeds the seed SD (rule 2).
3. Sealed test is touched **once per final configuration**, through
   `03_EVIDENCE/paper_runs/artifacts/audit_scripts/p6_eval_v11.py` (patched to
   read `input_norm`) and `scripts/pC2_letterbox.py`/`cgeval.py` for the
   deployed letterbox path; report lab stretch, lab letterbox, field letterbox
   and field stretch.
4. Paired bootstrap on the same test images against the v11 arm
   (`bootstrap_v11_raw.json` is the existing reference).
5. Final recipe gets 5-fold CV on train+val (rule 6).

## What this run does NOT do

Stage 0b (train/deploy geometry match), 0c (resolution), 0d (mask→box path),
and all of Stage 1 (augmentation/loss/schedule) are separate single-variable
experiments. This kernel changes exactly one thing.
