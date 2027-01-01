"""Training pipeline tests on CPU with a tiny random model and fake images.

    pytest -q tests/test_training.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from skinex.data.dataset import class_weights, load_split, select  # noqa: E402
from skinex.data.taxonomy import ATTRIBUTES, CLASSES  # noqa: E402
from skinex.training.ensemble import greedy_select  # noqa: E402
from skinex.training.metrics import compute_metrics  # noqa: E402
from skinex.training.registry import compare  # noqa: E402
from skinex.training.config import TrainConfig  # noqa: E402
from skinex.training.engine import make_loss  # noqa: E402


# ----------------------------------------------------------------------------- unit
def test_metrics_basic():
    y = np.array([0, 0, 5, 5])                     # MEL, MEL, NV, NV
    p = np.zeros((4, len(CLASSES)))
    p[[0, 1, 2, 3], [0, 5, 5, 5]] = 1              # one melanoma missed
    m = compute_metrics(y, p, ["dark(V-VI)"] * 2 + ["light(I-II)"] * 2)
    assert m["per_class"]["MEL"]["sensitivity"] == 0.5
    assert m["per_class"]["NV"]["sensitivity"] == 1.0
    assert m["balanced_accuracy"] == 0.75          # absent classes are not averaged in
    assert m["malignant"]["sensitivity"] == 0.5
    assert m["by_skin_group"]["dark(V-VI)"]["malignant_sensitivity"] == 0.5


def test_skin_group_score_ignores_classes_with_a_few_images():
    """One dark-skin nevus must not decide a group's balanced accuracy."""
    y = np.array([CLASSES.index("OBEN")] * 20 + [CLASSES.index("SCC")] * 10 + [CLASSES.index("NV")])
    good = np.eye(len(CLASSES))[y]
    bad = good.copy()
    bad[-1] = np.eye(len(CLASSES))[CLASSES.index("OBEN")]          # only the nevus is wrong
    dark = np.array(["dark(V-VI)"] * len(y))
    a, b = (compute_metrics(y, p, dark)["by_skin_group"]["dark(V-VI)"] for p in (good, bad))
    assert a["balanced_accuracy"] == b["balanced_accuracy"] == 1.0 and a["n_malignant"] == 10


def test_tta_override():
    from skinex.training.config import load_config
    # "none" is the no-flip view; it once became None and crashed the final predictions
    assert load_config(None, ["tta=none"]).tta == ["none"]
    assert load_config(None, ["tta=none,hflip"]).tta == ["none", "hflip"]
    assert load_config(None, ["train_classes=none"]).train_classes is None
    with pytest.raises(ValueError):
        load_config(None, ["tta=sideways"])


def test_balanced_subsample_keeps_rare_classes():
    from skinex.data.dataset import balanced_subsample
    df = pd.DataFrame({"y": [5] * 900 + [-1] * 500 + [7] * 30 + [0] * 70})
    sub = balanced_subsample(df, 400, seed=0)
    n = sub.y.value_counts()
    assert len(sub) <= 400 and n[7] == 30 and n[0] == 70      # rare classes kept whole
    assert n[5] == n[-1] == (400 - 100) // 2                   # common ones share the rest
    assert len(balanced_subsample(df, 5000, 0)) == len(df)
    # every dark-skin image survives, even of the common class
    df["skin_group"] = ["dark(V-VI)"] * 40 + ["light(I-II)"] * (len(df) - 40)
    sub = balanced_subsample(df, 400, seed=0, keep_skin=["dark(V-VI)"])
    assert (sub.skin_group == "dark(V-VI)").sum() == 40 and len(sub) <= 400
    with pytest.raises(ValueError, match="leaves no room"):
        balanced_subsample(df, 30, seed=0, keep_skin=["dark(V-VI)"])


def test_class_weights():
    w = class_weights([0, 0, 0, 0, 1], power=1.0, n_classes=3)
    assert w[2] == 0 and w[1] > w[0] and abs(w[:2].mean() - 1) < 1e-6


def test_class_weights_ignore_weak_labels():
    assert torch.equal(class_weights([0, 0, 1, -1, -1], 1.0, 3), class_weights([0, 0, 1], 1.0, 3))


def test_loss_with_weak_labels():
    torch.manual_seed(0)
    n, c = 6, len(CLASSES)
    out = {"cls": torch.randn(n, c), "ovr": torch.randn(n, c), "mal": torch.randn(n),
           "attr": torch.randn(n, len(ATTRIBUTES))}
    a, am = torch.zeros(n, len(ATTRIBUTES)), torch.zeros(n, len(ATTRIBUTES))
    w = torch.rand(c) + 0.5
    cfg = TrainConfig(model="x", loss_ovr=0.0, loss_mal=0.0, loss_attr=0.0, label_smoothing=0.1)
    loss = make_loss(cfg, w)
    y = torch.tensor([0, 5, 1, -1, -1, 2])
    # the 10-class part equals the standard weighted loss on the labelled images only
    known = y >= 0
    ref = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)(out["cls"][known], y[known])
    assert torch.allclose(loss(out, y, torch.zeros(n), a, am), ref, atol=1e-6)
    # a batch of only weak images trains the malignant head and stays finite
    cfg_mal = TrainConfig(model="x", loss_mal=1.0)
    all_weak = make_loss(cfg_mal, w)(out, torch.full((n,), -1), torch.ones(n), a, am)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(out["mal"], torch.ones(n))
    assert torch.isfinite(all_weak) and torch.allclose(all_weak, bce, atol=1e-6)


def test_greedy_ensemble_prefers_complementary_models():
    y = np.array([0, 1, 2, 3])
    good = np.eye(len(CLASSES))[[0, 1, 2, 9]] * 0.6 + 0.04   # wrong on the last image
    other = np.eye(len(CLASSES))[[9, 9, 9, 3]] * 0.9 + 0.01  # only right on the last
    bad = np.full((4, len(CLASSES)), 0.1)
    w, trace = greedy_select(y, {"good": good, "other": other, "bad": bad})
    assert trace[0][0] == "good" and "bad" not in w


def test_champion_gate():
    base = {"balanced_accuracy": 0.80, "malignant": {"sensitivity": 0.90},
            "by_skin_group": {"dark(V-VI)": {"n": 100, "balanced_accuracy": 0.70}}}
    better = {"balanced_accuracy": 0.82, "malignant": {"sensitivity": 0.91},
              "by_skin_group": {"dark(V-VI)": {"n": 100, "balanced_accuracy": 0.71}}}
    unfair = {**better, "by_skin_group": {"dark(V-VI)": {"n": 100, "balanced_accuracy": 0.60}}}
    cancers = {"n": 100, "balanced_accuracy": 0.71, "n_malignant": 40}
    a = {**base, "by_skin_group": {"dark(V-VI)": {**cancers, "malignant_sensitivity": 0.9}}}
    b = {**better, "by_skin_group": {"dark(V-VI)": {**cancers, "malignant_sensitivity": 0.8}}}
    assert not compare(b, a)[0]                  # same group score, but misses more cancers
    assert compare(better, None)[0]
    assert compare(better, base)[0]
    assert not compare(unfair, base)[0]          # better overall, worse on dark skin
    assert not compare(base, better)[0]


# ----------------------------------------------------------------------------- e2e
@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    for d in ("scripts", "src", "configs"):
        shutil.copytree(REPO / d, root / d)
    img = root / "data/img"
    img.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    labels = ["MEL", "NV", "BCC", "BKL"]
    for i in range(96):
        lab = labels[i % 4]
        colour = np.array([40 * (labels.index(lab) + 1), 80, 120], dtype=np.uint8)
        arr = np.clip(rng.normal(0, 20, (64, 64, 3)) + colour, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(img / f"{i}.jpg")
        split = "test" if i >= 80 else "train"
        rows.append({"path": f"data/img/{i}.jpg", "label": lab, "group_id": i,
                     "source_id": f"ISIC_{i:07d}",
                     "skin_group": ["light(I-II)", "dark(V-VI)"][i % 2],
                     "split": split, "fold": -1 if split == "test" else (i // 4) % 4})
    # weak-label images ("Benign" / "Malignant" only): train the malignant head only
    for k in range(12):
        i = 96 + k
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(img / f"{i}.jpg")
        split = "test" if k >= 10 else "train"
        rows.append({"path": f"data/img/{i}.jpg", "label": "MAL_UNSPEC" if k % 3 == 0 else "BEN_UNSPEC",
                     "group_id": i, "source_id": f"ISIC_{i:07d}", "skin_group": "light(I-II)",
                     "split": split, "fold": -1 if split == "test" else k % 4})
    (root / "data/splits").mkdir()
    pd.DataFrame(rows).to_csv(root / "data/splits/split_v1.csv", index=False)
    att = root / "data/raw/isic2018_task2"
    att.mkdir(parents=True)
    pd.DataFrame({"isic_id": [f"ISIC_{i:07d}" for i in range(40)],
                  **{a: [i % 2 for i in range(40)] for a in ATTRIBUTES}}
                 ).to_csv(att / "attributes.csv", index=False)
    return root


def _run(root, *args):
    r = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_train_resume_warmstart_ensemble_promote(project):
    root = project
    cfg = "configs/train/smoke.yaml"
    out = _run(root, "scripts/train.py", "--config", cfg)
    run = root / "outputs/runs/smoke"
    for f in ("last.pt", "best.pt", "preds_val.csv", "preds_test.csv", "metrics_test.json"):
        assert (run / f).exists(), f
    assert len((run / "history.jsonl").read_text().splitlines()) == 2
    assert "epoch 0 step 1/" in out and (run / "heartbeat").exists()   # progress + watchdog heartbeat
    assert "weak-label 7)" in out   # weak images in the train folds are trained on (3 are in the val fold) ...
    for part in ("val", "test"):                       # ... but never evaluated
        assert not pd.read_csv(run / f"preds_{part}.csv").label.str.endswith("_UNSPEC").any()
    df = load_split("data/splits/split_v1.csv", root)
    assert (df.y == -1).sum() == 12 and df.loc[df.label == "MAL_UNSPEC", "mal"].eq(1).all()
    assert (select(df, "test", 0).y >= 0).all() and (select(df, "train", 0).y == -1).any()
    assert not (load_split("data/splits/split_v1.csv", root, weak_labels=False).y < 0).any()

    # resume: asking for 3 epochs continues at epoch 2 instead of starting over
    out = _run(root, "scripts/train.py", "--config", cfg, "--set", "epochs=3")
    assert "resumed from epoch 2" in out
    assert len((run / "history.jsonl").read_text().splitlines()) == 3

    # warm-start a second model from a champion whose class list is in another order
    ck = torch.load(run / "best.pt", weights_only=False)
    order = list(reversed(CLASSES))
    for k in [k for k in ck["ema"] if k.startswith(("cls.", "ovr."))]:
        ck["ema"][k] = ck["ema"][k][[CLASSES.index(c) for c in order]]
    ck["classes"] = order
    torch.save(ck, root / "old_champion.pt")
    out = _run(root, "scripts/train.py", "--config", cfg, "--set", "name=smoke_ws",
               "--set", "init_from=old_champion.pt", "--set", "seed=7")
    assert "warm-started from old_champion.pt" in out

    # the smoke-test settings run_experiments.sh uses, end to end (tta=none once crashed here)
    _run(root, "scripts/train.py", "--config", cfg, "--fresh", "--set", "name=smoke_check",
         "--set", "out_dir=outputs/smoke", "--set", "epochs=1", "--set", "max_train_images=16",
         "--set", "subsample_keep_skin=none",
         "--set", "tta=none", "--set", "log_every=20", "--set", "accum_scale=2",
         "--set", "balanced_sampling=0.5")
    assert (root / "outputs/smoke/smoke_check/preds_test.csv").exists()

    # ensemble selection over both runs, then the champion gate
    _run(root, "scripts/select_ensemble.py", "--name", "ens")
    ens = root / "outputs/ensembles/ens"
    assert json.loads((ens / "weights.json").read_text())
    assert (ens / "preds_test.csv").exists()
    assert "Best combination" in (root / "docs/results/experiments.md").read_text()

    _run(root, "scripts/promote.py", "outputs/ensembles/ens")          # first -> champion
    assert (root / "outputs/registry/champion.json").exists()
    r = subprocess.run([sys.executable, "scripts/promote.py", "outputs/ensembles/ens"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode == 1 and "REJECTED" in r.stdout                # not strictly better
    assert "champion" in (root / "docs/results/model_history.md").read_text()


def test_pair_experts_and_layer_stack(project):
    """Runs after the test above (same project): ensemble 'ens' exists."""
    root = project
    ens = pd.read_csv(root / "outputs/ensembles/ens/preds_val.csv")
    assert {"o_MEL", "m_malignant", "a_globules"} <= set(ens.columns)   # all heads kept

    out = _run(root, "scripts/select_pairs.py", "--base", "outputs/ensembles/ens",
               "--template", "configs/train/smoke.yaml", "--min-images", "5", "--epochs", "1")
    cfgs = sorted((root / "configs/train/pairs").glob("pair_*.yaml"))
    assert any(c.name == "pair_MEL_NV.yaml" for c in cfgs), out
    assert "what separates them" in (root / "docs/design/pair_experts.md").read_text()

    _run(root, "scripts/train.py", "--config", "configs/train/pairs/pair_MEL_NV.yaml")
    exp = pd.read_csv(root / "outputs/runs/pair_MEL_NV/preds_val.csv")
    assert list(exp.path) == list(ens.path)          # expert predicts every val image
    _run(root, "scripts/select_ensemble.py", "--name", "ens2")
    assert "pair_MEL_NV" not in json.loads((root / "outputs/ensembles/ens2/weights.json").read_text())

    _run(root, "scripts/build_stack.py", "--base", "outputs/ensembles/ens", "--name", "st")
    st = root / "outputs/stacks/st"
    assert json.loads((st / "stack.json").read_text())["base"] == "outputs/ensembles/ens"
    assert (st / "metrics_test.json").exists()
    assert "base ensemble" in (root / "docs/results/stack.md").read_text()
    r = subprocess.run([sys.executable, "scripts/promote.py", "outputs/stacks/st"], cwd=root,
                       capture_output=True, text=True)
    assert r.returncode in (0, 1) and ("ACCEPTED" in r.stdout or "REJECTED" in r.stdout), r.stderr


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU refusal")
def test_refuses_to_train_on_cpu(project):
    r = subprocess.run([sys.executable, "scripts/train.py", "--config", "configs/train/smoke.yaml",
                        "--set", "name=cpu", "--set", "require_gpu=true"],
                       cwd=project, capture_output=True, text=True)
    assert r.returncode != 0 and "no usable GPU" in r.stderr


def _launch(tmp_path, *args, systemd=True, running=False):
    """scripts/launch.sh with fake systemctl / systemd-run (they record their arguments)."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts/launch.sh", root / "scripts")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "systemctl").write_text(
        "#!/usr/bin/env bash\n"
        f'[ "$2" = is-active ] && exit {0 if running else 3}\n'
        f"exit {0 if systemd else 1}\n")
    (fake / "systemd-run").write_text(f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {tmp_path}/args\n")
    for f in fake.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:/usr/bin:/bin"}
    r = subprocess.run(["bash", "scripts/launch.sh", *args], cwd=root, env=env,
                       capture_output=True, text=True, timeout=60)
    return r, root


def test_launch_runs_job_as_systemd_user_unit(tmp_path):
    r, root = _launch(tmp_path, "full", "EPOCHS=8", "SMOKE=0", "--", "bash", "run.sh")
    assert r.returncode == 0, r.stderr
    args = (tmp_path / "args").read_text().split("\n")
    assert "--user" in args and "--unit=full" in args and "--same-dir" in args
    assert "--setenv=EPOCHS=8" in args and "--setenv=SMOKE=0" in args
    assert args[args.index("--") + 1:args.index("--") + 3] == ["bash", "run.sh"]
    assert f"StandardOutput=append:{root}/outputs/logs/full.log" in args
    r, _ = _launch(tmp_path / "again", "full", "--", "bash", "run.sh", running=True)
    assert r.returncode == 1 and "already running" in r.stderr                  # never twice


def test_launch_falls_back_without_systemd_and_rejects_bad_input(tmp_path):
    r, root = _launch(tmp_path / "a", "job", "MSG=hi", "--", "bash", "-c", "echo got $MSG",
                      systemd=False)
    assert r.returncode == 0 and "setsid nohup" in r.stdout
    log = root / "outputs/logs/job.log"
    for _ in range(50):
        if "got hi" in log.read_text():
            break
        time.sleep(0.1)
    assert "got hi" in log.read_text()
    for i, bad in enumerate(("../x", "full.timer", "-x")):                      # bad names
        assert _launch(tmp_path / f"b{i}", bad, "--", "true")[0].returncode == 2
    assert _launch(tmp_path / "c", "job", "not-a-var", "--", "true")[0].returncode == 2
    assert _launch(tmp_path / "d", "job", "--")[0].returncode == 2               # no command


def _runner(tmp_path, ngpu, **env_extra):
    """run_experiments.sh with a fake torchrun (and fake nvidia-smi listing ngpu GPUs)."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts/run_experiments.sh", root / "scripts")
    shutil.copy(REPO / "scripts/_train_lib.sh", root / "scripts")
    (root / "scripts/select_ensemble.py").write_text("print('ensemble ran')\n")
    (root / "data/splits").mkdir(parents=True)
    (root / "data/splits/split_v1.csv").write_text("x\n")
    fake = tmp_path / "bin"
    fake.mkdir()
    # model "hang" goes silent forever; any other model "trains" at once
    (fake / "torchrun").write_text("#!/usr/bin/env bash\n"
                                   'case "$*" in *hang*) sleep 600;; '
                                   '*) echo "trained gpu=${CUDA_VISIBLE_DEVICES:-all} $*";; esac\n')
    if ngpu:
        (fake / "nvidia-smi").write_text("#!/usr/bin/env bash\n" + "".join(
            f"echo 'GPU {g}: fake'\n" for g in range(ngpu)))
    for f in fake.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{Path(sys.executable).parent}:/usr/bin:/bin",
           "STALL_SEC": "2", "POLL_SEC": "1", "TORCHRUN": "torchrun", **env_extra}
    r = subprocess.run(["bash", "scripts/run_experiments.sh"], cwd=root, env=env,
                       capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr


def test_stall_watchdog_stops_a_hung_run(tmp_path):
    """A run that stops touching its heartbeat is killed and the next model starts."""
    out = _runner(tmp_path, 0, SMOKE="0", CONFIGS="hang ok")
    assert "mode: ddp" in out    # no nvidia-smi -> 1 "GPU"
    assert "hang: no progress" in out and "hang FAILED" in out, out
    assert "[ok] trained gpu=all" in out and "ensemble ran" in out


def test_two_gpus_train_different_models_in_parallel(tmp_path):
    out = _runner(tmp_path, 2, CONFIGS="a b c", EPOCHS="8", MAX_TRAIN="30000")
    assert "3 model(s) to train, 2 GPU(s), mode: parallel" in out, out
    # smoke test on each GPU separately, then every model once, on one GPU, same effective batch
    assert "[smoke_gpu0] trained gpu=0" in out and "[smoke_gpu1] trained gpu=1" in out
    for m in "abc":
        assert out.count(f"== {m}_e8_n30k finished") == 1, out
        assert (f"name={m}_e8_n30k --set epochs=8 --set max_train_images=30000 "
                "--set accum_scale=2") in out
    assert {ln.split("gpu=")[1][0] for ln in out.splitlines() if "] trained gpu=" in ln} == {"0", "1"}
    # a single remaining model uses both GPUs together
    out = _runner(tmp_path / "one", 2, CONFIGS="a", SMOKE="0")
    assert "mode: ddp" in out and "[a] trained gpu=all" in out and "accum_scale" not in out, out


def test_choose_threshold_reaches_target_on_val(tmp_path):
    """Threshold picked on validation catches >= 95% of cancers there; test is only scored."""
    from skinex.data.taxonomy import MALIGNANT
    rng = np.random.default_rng(0)
    ens = tmp_path / "ens"
    ens.mkdir()

    def fake(n):
        labels = rng.choice(CLASSES, n)
        mal = np.isin(labels, list(MALIGNANT))
        p = rng.random((n, len(CLASSES)))
        p[mal, CLASSES.index("MEL")] += 2 * rng.random(mal.sum())   # cancers score higher, with overlap
        p /= p.sum(1, keepdims=True)
        df = pd.DataFrame({"path": [f"{i}.jpg" for i in range(n)], "label": labels,
                           "y": [CLASSES.index(c) for c in labels], "skin_group": "light(I-II)"})
        for i, c in enumerate(CLASSES):
            df[f"p_{c}"] = p[:, i]
        df["m_malignant"] = np.clip(mal * 0.5 + rng.random(n) * 0.6, 0, 1)
        return df

    fake(400).to_csv(ens / "preds_val.csv", index=False)
    fake(400).to_csv(ens / "preds_test.csv", index=False)
    out = subprocess.run([sys.executable, str(REPO / "scripts/choose_threshold.py"), str(ens),
                          "--report", str(tmp_path / "op.md")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    res = json.loads((ens / "operating_point.json").read_text())
    assert res["parts"]["val"]["sensitivity"] >= 0.95
    assert res["score"] in res["val_auc"] and "test" in res["parts"]
    assert "light(I-II)" in res["parts"]["test"]["by_skin_group"]
    assert "Trade-off on validation" in (tmp_path / "op.md").read_text()


def test_balanced_sampler_evens_out_classes_and_splits_across_ranks():
    from skinex.data.dataset import BalancedSampler
    y = np.array([5] * 900 + [0] * 90 + [7] * 10)            # NV-heavy, like the real data
    s = BalancedSampler(y, power=1.0, seed=0)
    assert len(s) == len(y)
    drawn = y[list(s)]
    share = {c: (drawn == c).mean() for c in (5, 0, 7)}
    assert all(0.25 < v < 0.42 for v in share.values()), share  # ~1/3 each
    half = y[list(BalancedSampler(y, power=0.5, seed=0))]
    assert (half == 7).mean() > 0.05 and (half == 5).mean() > 0.5    # in between
    s.set_epoch(1)
    assert list(s) != list(BalancedSampler(y, power=1.0, seed=0))   # new draw each epoch
    r0, r1 = (list(BalancedSampler(y, 1.0, rank=r, world=2, seed=0)) for r in (0, 1))
    assert len(r0) == len(r1) == 500


def test_calibrate_classes_learns_on_val_and_lifts_rare_classes(tmp_path):
    rng = np.random.default_rng(0)
    ens = tmp_path / "ens"
    ens.mkdir()

    def fake(n):
        y = rng.choice(len(CLASSES), n, p=[0.05] * 5 + [0.55] + [0.05] * 4)
        logits = rng.normal(size=(n, len(CLASSES)))
        logits[np.arange(n), y] += 1.5                       # informative ...
        logits[:, CLASSES.index("NV")] += 1.2                # ... but biased towards NV
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        df = pd.DataFrame({"path": [f"{i}.jpg" for i in range(n)], "y": y,
                           "label": [CLASSES[i] for i in y], "skin_group": "unknown"})
        for i, c in enumerate(CLASSES):
            df[f"p_{c}"] = p[:, i]
        return df

    fake(4000).to_csv(ens / "preds_val.csv", index=False)
    fake(4000).to_csv(ens / "preds_test.csv", index=False)
    r = subprocess.run([sys.executable, str(REPO / "scripts/calibrate_classes.py"), str(ens),
                        "--report", str(tmp_path / "cb.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((ens / "class_bias.json").read_text())
    assert res["bias"][CLASSES.index("NV")] < 0                   # NV pushed down
    t = res["parts"]["test"]
    assert t["balanced_accuracy_after"] > t["balanced_accuracy_before"] + 0.02


def test_long_run_configs_load():
    from skinex.training.config import load_config
    for n in ("swinv2_base_384", "effnetv2_m_384", "eva02_base_448"):
        cfg = load_config(str(REPO / f"configs/train/{n}_long.yaml"))
        assert cfg.name == f"{n}_long" and cfg.balanced_sampling == 0.5
        assert cfg.init_from == f"outputs/runs/{n}_e8/best.pt" and cfg.epochs == 20


def test_extend_split_keeps_base_frozen_and_blocks_copies():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ext", REPO / "scripts/07_extend_split.py")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    base = pd.DataFrame({"path": [f"b{i}.jpg" for i in range(6)], "label": ["NV"] * 6,
                         "group_id": range(6), "split": ["train"] * 4 + ["test"] * 2,
                         "fold": [0, 1, 2, 3, -1, -1]})
    bh = [(f"m{i}", (i + 1) << 40) for i in range(6)]
    n = 40
    labels = ["SCC", "AK", "BCC", "MEL"] * 10
    new = pd.DataFrame({"path": [f"n{i}.png" for i in range(n)], "label": labels,
                        "lesion_id": [f"l{i}" for i in range(n)],
                        "patient_id": [f"p{i // 2}" for i in range(n)]})   # 2 images / patient
    rng = np.random.default_rng(0)                  # unrelated images: random 64-bit hashes
    nh = [(f"x{i}", int(rng.integers(0, 2**63))) for i in range(n)]
    nh[0] = ("m4", 123)                          # exact copy of a base test image
    nh[1] = ("y1", (5 << 40) | 1)                # 1 bit from base image 4
    # an unlabelled row in front must not shift the hashes of the rows after it
    new = pd.concat([pd.DataFrame({"path": ["u.png"], "label": [None], "lesion_id": ["u"],
                                   "patient_id": ["u"]}), new], ignore_index=True)
    nh = [("u", int(rng.integers(0, 2**63)))] + nh
    out = ext.extend(base, new, bh, nh, "test_phone", 0.2, 4, 0)
    pd.testing.assert_frame_equal(out.iloc[:6].reset_index(drop=True)[base.columns],
                                  base, check_dtype=False)
    added = out.iloc[6:]
    assert len(added) == n - 2 and not added.path.isin(["n0.png", "n1.png"]).any()
    assert set(added.split) == {"train", "test_phone"} and (added.fold == -1).all()
    pid = dict(zip(new.path, new.patient_id))
    per_patient = added.assign(p=added.path.map(pid)).groupby("p").split.nunique()
    assert (per_patient == 1).all()              # a patient never sits in both parts
    # a dataset that is mostly already in the base split is refused, not frozen half-empty
    with pytest.raises(SystemExit, match="nothing written"):
        ext.extend(base, new, bh, [("m4", 5 << 40)] * 20 + nh[20:], "test_phone", 0.2, 4, 0)
    # a base patient or an unreadable file never enters the new parts
    b2 = base.assign(patient_id=["p9"] + [None] * 5)
    nh[10] = (None, None)
    out = ext.extend(b2, new, bh, nh, "test_phone", 0.2, 4, 0)
    assert "p9" not in set(out.iloc[6:].patient_id) and new.path[10] not in set(out.path)
    # a frozen test part is never extended; --test-frac 0 trains on everything new
    with pytest.raises(SystemExit, match="already has a frozen"):
        ext.extend(out, new, bh, nh, "test_phone", 0.2, 4, 0)
    out = ext.extend(base, new, bh, nh, "test_phone", 0.0, 4, 0)
    assert set(out.iloc[6:].split) == {"train"}


def test_phone_subset_scores_only_unseen_patients(tmp_path):
    """Phone photos are found through their hash; a patient also in train is left out."""
    rng = np.random.default_rng(0)
    img = tmp_path / "img"
    img.mkdir()
    split, phone = [], []
    for i in range(12):
        im = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).resize((64, 64))
        im.save(img / f"s{i}.png")
        im.save(img / f"p{i}.png")
        lab = ["BCC", "NV"][i % 2]
        split.append({"path": str(img / f"s{i}.png"), "label": lab, "fold": -1,
                      "split": "train" if i < 4 else "test"})
        phone.append({"path": str(img / f"p{i}.png"), "label": lab,
                      "patient_id": "pad_0" if i in (0, 4) else f"pad_{i}"})   # 0 train, 4 test
    pd.DataFrame(split).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame(phone).to_csv(tmp_path / "phone.csv", index=False)
    d = pd.DataFrame(split)
    d = d[d.split == "test"].assign(y=lambda x: x.label.map(CLASSES.index), skin_group="unknown")
    for c in CLASSES:
        d[f"p_{c}"] = (d.label == c).astype(float)
    d.to_csv(tmp_path / "preds_test.csv", index=False)
    (tmp_path / "operating_point.json").write_text(json.dumps({"score": "classes", "threshold": 0.5}))
    r = subprocess.run([sys.executable, str(REPO / "scripts/phone_subset.py"), str(tmp_path),
                        "--split", str(tmp_path / "split.csv"), "--phone", str(tmp_path / "phone.csv"),
                        "--report", str(tmp_path / "r.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "train and test: **1**, which touches 1 of 8" in r.stdout, r.stdout
    assert "never seen in training: 7 images" in r.stdout and "(3/3, 95% CI 44–100%)" in r.stdout


def test_large_model_configs_match_the_base_effective_batch():
    import timm
    from skinex.training.config import load_config
    for n in ("swinv2", "convnextv2"):
        big, base = (load_config(str(REPO / f"configs/train/{n}_{s}_384.yaml")) for s in ("large", "base"))
        assert big.name == f"{n}_large_384" and timm.is_model_pretrained(big.model)
        assert big.batch_size * big.grad_accum == base.batch_size * base.grad_accum
