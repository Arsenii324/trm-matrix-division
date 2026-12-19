# Older scientific source and exact checkpoints of evidence

These are two completed historical studies, not new jobs. Both distinguish
actual state updates, the training recipe, and the final readout.

1. **E10**, fixed six-free-bit pinned paths. The original source
   [development scheduler](../../../experiments/E10/run.py), [saved-output
   grader](../../../experiments/E10/regrade.py), and
   [fixed 800-update contrast config](../../../experiments/E10/contrast/control.py)
   are now included alongside their [original receipts](evidence/e10/).
   Driver and model-source identities match the exact pre-test selection.
   The 12,800 figure is the selected **training optimization count**; eight
   is the recorded reference evaluation cap, not the training count. The
   three accepted development receipts do not substitute for the separately
   archived held trajectory comparison.
2. **Finite RESET/PARITY training-objective check.** The
   [training-side source](../../../experiments/REC1/conditional_objective_causal_path.py)
   and [prelock](../../../experiments/REC1/conditional-objective-causal-path.md)
   distinguish causal prefix inference, the gradients of the two kinds of
   supervised loss, and one real AdamW update. See the [original closed
   receipts](evidence/finite-objective/). Future-literal sensitivity of a
   training component is not proof that the same future can alter the
   prefix prediction at inference, or that removing the component improves
   held results. That later result is separate in the
   [F36 archive](../finite-state/F36-prefix-supervision/README.md).

From the repository root, `python repro/2026-12-19/legacy-training-checkpoints/verify.py`
checks all source and closed-output identities (standard library only). It
does not run training or infer new answers. The first model architectures
and the F36 data are already released separately and are not recopied.
Current experiments, unreleased held inputs, checkpoints and unrelated
solver arms are outside this archive.
