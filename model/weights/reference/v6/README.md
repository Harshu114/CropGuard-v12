# v6 reference run (archived — do not touch until v7 comparison)

Pulled 2026-10-10 from Kaggle kernel `ganrajlongadge/cropguard-v6-train`
(script version 356511830, status COMPLETE, exit 0 after all 5 stages).

| file | what it is |
|---|---|
| `best_stage5.pt` | stage-5 (full multi-task + severity) best-val checkpoint, ~32 MB |
| `student_best.pt` | plain `model.state_dict()` snapshot of the stage-5 best weights, ~11 MB |
| `cropguard-v6-train.log` | full kernel stdout log |

## Reference scores (final epoch, stage 5)

```
ep 9 VAL det_cls 0.429 det_box 0.164 det_dfl 3.113 cls 0.285 seg 0.280 sev 0.065 total 6.743
```

## Notes

- Stage-5 val was flat across epochs 7-9 (6.746 -> 6.734 -> 6.743): the run had
  converged; more stage-5 epochs would not have helped.
- These are the numbers v7 has to beat on the SAME val protocol. v7 items that
  should move them: lesion-gated classification (cls 0.285 -> target < 0.25),
  stride-4 skip in the seg decoder (seg 0.280), consistency loss.
- Backed by same architecture as v5 (`model/architecture/model.py`); the
  checkpoint dict layout is `{model, opt, scaler, stage, epoch, best, args}`.
- While working on v7, treat this directory as read-only; `rank_ckpts.py` and
  `eval_tta.py` can be pointed here for a side-by-side comparison after v7
  finishes stage 5.
