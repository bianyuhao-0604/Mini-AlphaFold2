"""Write the training history, loss plot and optional final validation report."""

import json
from pathlib import Path

from ..eval.run_eval import run_eval


class TrainingReporter:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.history = self.out_dir / "training_metrics.in_progress.jsonl"
        self.history.write_text("", encoding="utf-8")

    def record(self, step, samples_seen, metrics):
        row = {"step": step, "samples_seen": samples_seen, **metrics}
        with self.history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")

    def finish(self, trainer, model_cfg, eval_data_cfg, val_manifest, training_rows):
        stride = max(1, (trainer.step + 799) // 800)
        points = []
        min_loss, max_loss = float("inf"), float("-inf")
        with self.history.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                step, loss = row["step"], row["loss"]
                min_loss, max_loss = min(min_loss, loss), max(max_loss, loss)
                if step == 1 or step == trainer.step or step % stride == 0:
                    points.append((step, loss))

        curve = self.out_dir / "loss_curve.svg"
        _write_loss_curve(curve, points, min_loss, max_loss)
        self.history.replace(self.out_dir / "training_metrics.jsonl")
        validation = self._evaluate(trainer, model_cfg, eval_data_cfg, val_manifest, training_rows)
        summary = {
            "checkpoint": "latest.pt",
            "steps": trainer.step,
            "samples_seen": trainer.samples_seen,
            "skipped_updates": trainer.nan_skips,
            "first_loss": points[0][1],
            "final_loss": points[-1][1],
            "minimum_loss": min_loss,
            "history": "training_metrics.jsonl",
            "loss_curve": curve.name,
            "validation": validation,
        }
        _write_json(self.out_dir / "training_report.json", summary)
        print(f"[train] report -> {self.out_dir / 'training_report.json'}", flush=True)

    def _evaluate(self, trainer, model_cfg, data_cfg, manifest, training_rows):
        result = {"manifest": str(manifest)}
        if not manifest.is_file():
            return {**result, "status": "skipped", "reason": "validation manifest not found"}

        try:
            train_ids = {row["sample_id"] for row in training_rows}
            with manifest.open(encoding="utf-8") as handle:
                rows = (json.loads(line) for line in handle if line.strip())
                overlap = sum(
                    (row.get("sample_id") or row.get("sample", {}).get("sample_id")) in train_ids
                    for row in rows
                )
            if overlap:
                reason = f"{overlap} validation rows also appear in the training dataset"
                print(f"[train] validation skipped: {reason}", flush=True)
                return {**result, "status": "skipped", "reason": reason}

            print(f"[train] evaluating final checkpoint on {manifest}", flush=True)
            metrics = run_eval(manifest, trainer.model.eval(), model_cfg, data_cfg, trainer.device,
                               out=None, recycle_iters=model_cfg.recycle_infer)
            count = sum(metrics["n_per_bucket"].values())
            if not count:
                return {**result, "status": "skipped", "reason": "no scoreable validation chains"}
            overall = sum(metrics["buckets"][key] * n for key, n in metrics["n_per_bucket"].items()) / count
            _write_json(self.out_dir / "eval_report.json", {
                **result, "checkpoint": "latest.pt", "scored_chains": count,
                "overall_lddt_ca": overall, **metrics,
            })
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            print(f"[train] validation failed: {exc}", flush=True)
            return {**result, "status": "failed", "reason": str(exc)}
        return {**result, "status": "completed", "report": "eval_report.json",
                "scored_chains": count, "overall_lddt_ca": overall}


def _write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_loss_curve(path, points, minimum, maximum):
    left, top, width, height = 88, 52, 672, 260
    max_step = points[-1][0]
    padding = max(abs(minimum) * 0.05, 0.01) if minimum == maximum else 0
    low, high = minimum - padding, maximum + padding
    x_span = max(max_step - 1, 1)
    positions = [
        (left + width * (step - 1) / x_span, top + height * (high - loss) / (high - low))
        for step, loss in points
    ]
    coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in positions)
    x_last, y_last = positions[-1]
    ticks = []
    for i in range(5):
        y = top + height * i / 4
        loss = high - (high - low) * i / 4
        ticks.append(f'<path d="M {left} {y} h {width}" stroke="#e2e8f0"/>')
        ticks.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{loss:.4g}</text>')
    for step in sorted({1, max_step, (1 + max_step) // 2}):
        x = left + width * (step - 1) / x_span
        ticks.append(f'<text x="{x:.2f}" y="{top + height + 22}" text-anchor="middle">{step}</text>')
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="380" viewBox="0 0 800 380">'
        '<title>Training loss by optimizer step</title>'
        '<rect width="800" height="380" fill="white"/>'
        '<g fill="#0f172a" font-family="sans-serif" font-size="12">'
        '<text x="88" y="30" font-size="18">Training loss</text>'
        + "".join(ticks)
        + f'<path d="M {left} {top} v {height} h {width}" fill="none" stroke="#64748b"/>'
        + '<text x="424" y="362" text-anchor="middle">Optimizer step</text></g>'
        + f'<polyline points="{coordinates}" fill="none" stroke="#2563eb" stroke-width="2"/>'
        + f'<circle cx="{x_last:.2f}" cy="{y_last:.2f}" r="3" fill="#2563eb"/></svg>\n',
        encoding="utf-8",
    )
