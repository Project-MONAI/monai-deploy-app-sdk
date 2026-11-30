#!/usr/bin/env python
"""Phase 58 (58-03) DAG-02 gate — SlideWindowOperator model_load_hook unit suite.

CPU-only, headless, no GPU, no model weights, no DICOM. Proves the hook is a
CONSTRUCTOR kwarg (the 32-04 Rule-1 race fix ported to totalsegmentator-fast):

The 32-04 race (cchmc, Phase 32): holoscan 4.2's Operator.__init__ invokes
setup() — which loads the model and reads the hook — BEFORE the constructor
body finishes. Any after-construction assignment (e.g. compose-time
`op.model_load_hook = ...`) is always None at load time, so CheckHealth
reports models: []. The hook therefore MUST be a constructor parameter.

Test strategy: real SlideWindowOperator construction with the GPU load path
stubbed —
  * my_app.operators.slidewindow_operator.assert_cuda_available -> no-op
  * my_app.operators.slidewindow_operator.load_model_bundle -> stub bundle
    (config_name=3d_fullres, use_gaussian=False, use_mirroring=False so setup()
    does no gaussian kernel build and _load_model does no TTA work)
No run_async, no graph execution — construction alone triggers setup() ->
_load_model() -> the hook call site.

Checks:
  H1 fires-during-init: hook passed AT CONSTRUCTION fires exactly once by the
     time the constructor returns (race proof: an after-construction
     assignment would give 0 fires).
  H2 record-shape: the hook receives a dict containing ALL
     model_registry._FIELDS keys (config/trainer/folds/patch_size/mirror_axes).
  H3 registry-integration: model_load_hook=model_registry.register ->
     model_registry.models() NON-EMPTY after operator init (the DAG-02
     acceptance: CheckHealth models[] populated), config == "3d_fullres";
     first-wins dedupe keeps exactly one entry across two loads.
  H4 none-default-noop: constructed WITHOUT model_load_hook -> clean
     construction, model_load_count == 1, getattr(op, "model_load_hook") is
     None (batch behavior unchanged).
  H5 gated-path: gated=True + hook still fires exactly once (hook site is in
     _load_model, independent of the CountCondition branch).
  H6 idempotence: a second _load_model() returns the cached bundle without
     re-firing the hook (INF-008 load-once semantics preserved).

Run:
  cd examples/apps/totalsegmentator-fast
  /tmp/monai-env/.venv/bin/python scripts/test_model_load_hook.py

Exit: 0 iff every check passes; 1 otherwise.
Machine lines: `HOOK: <name> — PASS/FAIL`, final
`HOOK: ALL CHECKS PASS — VERDICT: SAFE` (or `VERDICT: UNSAFE`).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

import my_app.model_registry as model_registry  # noqa: E402
import my_app.operators.slidewindow_operator as swop_mod  # noqa: E402
from my_app.operators.slidewindow_operator import ModelBundle, SlideWindowOperator  # noqa: E402
from monai.deploy.core import Application  # noqa: E402

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"HOOK: {name} — {'PASS' if cond else 'FAIL'}{(' — ' + detail) if detail and not cond else ''}", flush=True)
    if not cond:
        FAILURES.append(name)


def make_stub_bundle() -> ModelBundle:
    """Stub with exactly the attributes setup()/_load_model() read (no GPU)."""
    return ModelBundle(
        config_name="3d_fullres",
        trainer_name="stub-trainer",
        network=SimpleNamespace(),  # never touched when gaussian/mirroring are off
        fold_state_dicts=[{}],
        mirror_axes=None,
        patch_size=(128, 128, 128),
        num_segmentation_heads=117,
        num_input_channels=1,
        use_mirroring=False,
        use_gaussian=False,
        tile_step_size=0.5,
        device="cuda",  # never touched on CPU — no inference, no gaussian build
    )


def main() -> int:
    # ---- stub the GPU load path (CPU-only test) ----------------------------
    swop_mod.assert_cuda_available = lambda: None
    swop_mod.load_model_bundle = lambda *a, **k: make_stub_bundle()

    # ---- H1: hook passed at construction fires exactly once by constructor return
    hooks: list = []
    app = Application()
    try:
        op = SlideWindowOperator(app, model_path="stub", part="organs",
                                 model_load_hook=hooks.append, name="sw_hook")
        constructed = True
        err = ""
    except Exception as exc:  # noqa: BLE001  (RED: pre-fix, the kwarg leaks into
        constructed = False          # holoscan Operator.__init__ and raises there)
        err = repr(exc)
    check("H1a constructor accepts model_load_hook kwarg", constructed, err)
    check("H1b hook fired exactly once BY constructor return (32-04 race proof)",
          constructed and len(hooks) == 1, f"fires={len(hooks)} (0 = after-construction assignment lost the race)")

    # ---- H2: hook payload carries every model_registry._FIELDS key --------
    if constructed and hooks:
        rec = hooks[0]
        missing = [f for f in model_registry._FIELDS if f not in rec]
        check("H2a record is a dict", isinstance(rec, dict), f"type={type(rec).__name__}")
        check("H2b record has ALL model_registry._FIELDS keys", not missing, f"missing={missing}")
        check("H2c record.config == '3d_fullres'", rec.get("config") == "3d_fullres", f"got={rec.get('config')!r}")
    else:
        for nm in ("H2a record is a dict", "H2b record has ALL model_registry._FIELDS keys",
                   "H2c record.config == '3d_fullres'"):
            check(nm, False, "no hook fired (H1 failed)")

    # ---- H3: registry integration — models() non-empty after init ---------
    model_registry.reset()
    app2 = Application()
    try:
        op2 = SlideWindowOperator(app2, model_path="stub", part="organs",
                                  model_load_hook=model_registry.register, name="sw_reg")
        reg_ok = True
        err = ""
    except Exception as exc:  # noqa: BLE001
        op2 = None
        reg_ok = False
        err = repr(exc)
    models = model_registry.models()
    check("H3a model_registry.models() NON-EMPTY after operator init (DAG-02)",
          reg_ok and len(models) >= 1, f"models={models} {err}")
    check("H3b registered entry config == '3d_fullres'",
          bool(models) and models[0].get("config") == "3d_fullres", f"models={models}")
    # first-wins dedupe: a second load with the same config stays at one entry
    if reg_ok:
        op2._load_model()
    check("H3c duplicate register dropped (first-wins, one entry)",
          reg_ok and len(model_registry.models()) == 1, f"models={model_registry.models()}")
    model_registry.reset()
    check("H3d reset() clears the registry", len(model_registry.models()) == 0,
          f"models={model_registry.models()}")

    # ---- H4: no-hook construction is a strict no-op (batch default) -------
    app3 = Application()
    try:
        op3 = SlideWindowOperator(app3, model_path="stub", part="organs", name="sw_batch")
        no_hook_ok = True
        err = ""
    except Exception as exc:  # noqa: BLE001
        no_hook_ok = False
        err = repr(exc)
    check("H4a construction without model_load_hook is clean", no_hook_ok, err)
    check("H4b model_load_hook attribute is None by default",
          no_hook_ok and getattr(op3, "model_load_hook", None) is None,
          f"got={getattr(op3, 'model_load_hook', '<missing>')!r}")
    check("H4c model still loaded once (batch behavior unchanged)",
          no_hook_ok and op3.model_load_count == 1 and op3._bundle is not None,
          f"count={getattr(op3, 'model_load_count', '?')}")

    # ---- H5: gated (P9 OOM-fix) path still fires the hook exactly once ----
    app4 = Application()
    gated_hooks: list = []
    try:
        op4 = SlideWindowOperator(app4, model_path="stub", part="organs", gated=True,
                                  model_load_hook=gated_hooks.append, name="sw_gated")
        gated_ok = True
        err = ""
    except Exception as exc:  # noqa: BLE001
        gated_ok = False
        err = repr(exc)
    check("H5a gated=True + hook constructs cleanly", gated_ok, err)
    check("H5b gated hook fired exactly once (hook site independent of condition branch)",
          gated_ok and len(gated_hooks) == 1, f"fires={len(gated_hooks)} {err}")

    # ---- H6: idempotence — second _load_model() does not re-fire ----------
    if constructed:
        before = len(hooks)
        ret = op._load_model()
        check("H6a second _load_model() returns cached bundle", ret is op._bundle)
        check("H6b no re-fire on cached load (INF-008)", len(hooks) == before == 1,
              f"fires={len(hooks)}")
        check("H6c model_load_count unchanged (still 1)", op.model_load_count == 1,
              f"count={op.model_load_count}")
    else:
        for nm in ("H6a second _load_model() returns cached bundle",
                   "H6b no re-fire on cached load (INF-008)",
                   "H6c model_load_count unchanged (still 1)"):
            check(nm, False, "H1 failed — no operator instance")

    print(f"HOOK: {'ALL CHECKS PASS' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}"
          f" — VERDICT: {'SAFE' if not FAILURES else 'UNSAFE'}", flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
