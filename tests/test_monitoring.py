import json
import sys

import nitpick_chan.monitoring as mon
import nitpick_chan.training as tp


def test_training_logger_writes_flushed_jsonl(tmp_path):
    logger = mon.TrainingLogger(tmp_path, tensorboard=False)
    logger.log_step(1, 1, 0.5, 1e-5, 1e-6, 0.5, 1.0, 100.0, 1.2, micro_batch=3)
    # Readable while still open (realtime).
    lines = (tmp_path / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["event"] == "step"
    assert rec["step"] == 1 and rec["epoch"] == 1
    assert rec["train_loss"] == 0.5
    logger.log_validation(1, 1, 0.6, 0.55, best_score=0.6, is_best=True, pairs=8)
    logger.log_epoch(1, 0.5, 0.6, 0.55, 10.0)
    logger.close()
    recs = [json.loads(x) for x in (tmp_path / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in recs] == ["step", "val", "epoch"]
    assert recs[1]["val_acc"] == 0.55 and recs[1]["is_best"] is True
    assert recs[2]["seconds"] == 10.0


def test_training_logger_tensorboard(tmp_path):
    logger = mon.TrainingLogger(tmp_path, tensorboard=True)
    logger.log_step(1, 1, 0.5, 1e-5, 1e-6, 0.5, 1.0, 100.0)
    logger.log_validation(1, 1, 0.6, 0.55, best_score=0.6, is_best=True, pairs=8)
    logger.log_epoch(1, 0.5, 0.6, 0.55, 10.0)
    try:
        import tensorboard  # noqa: F401
        has_tb = True
    except Exception:
        has_tb = False
    logger.close()
    if has_tb:
        events = list((tmp_path / "tb_logs").glob("events.out.tfevents.*"))
        assert events


def test_tee_output_captures_and_restores(tmp_path):
    old_out, old_err = sys.stdout, sys.stderr
    log_path = tmp_path / "train.log"
    with mon.tee_output(log_path):
        print("hello-tee-marker", flush=True)
    assert sys.stdout is old_out and sys.stderr is old_err
    assert "hello-tee-marker" in log_path.read_text(encoding="utf-8")


def test_training_logger_snapshot_event(tmp_path):
    with mon.TrainingLogger(tmp_path, tensorboard=False) as logger:
        logger.log_snapshot(1, 3000, 750, str(tmp_path / "snap"))
    rec = json.loads((tmp_path / "train_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["event"] == "snapshot"
    assert rec["micro_step"] == 3000 and rec["step"] == 750


def test_parse_args_log_flags():
    args = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv"])
    assert args.log_every == 10
    assert args.tensorboard is True
    assert args.eval_steps == 0
    assert args.snapshot_steps == ""
    args2 = tp.parse_args(["--train-csv", "t.csv", "--val-csv", "v.csv",
                           "--log-every", "5", "--no-tensorboard", "--eval-steps", "25",
                           "--snapshot-steps", "2000,3000,4000"])
    assert args2.log_every == 5
    assert args2.tensorboard is False
    assert args2.eval_steps == 25
    assert args2.snapshot_steps == "2000,3000,4000"
