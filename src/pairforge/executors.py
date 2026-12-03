"""Run score batches locally or on optional Ray Data actors."""
import json
import os

from .models import Scorer


def score_batch(scorer, rows):
    return [
        {"sample_id": row["sample_id"], "score": score}
        for row, score in zip(rows, scorer.score(rows), strict=True)
    ]


def locally(work, scorer_mode, fixtures):
    scorer = Scorer(scorer_mode, fixtures)
    for index, rows in work:
        yield index, score_batch(scorer, rows)


class RayScorer:
    def __init__(self, mode, fixtures):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        self.scorer = Scorer(mode, fixtures)
        if mode == "clip":
            self.scorer.torch.set_num_threads(1)

    def __call__(self, batch):
        return {
            "index": batch["index"],
            "result": [json.dumps(score_batch(self.scorer, json.loads(payload)), allow_nan=False)
                       for payload in batch["payload"]],
        }


def with_ray(work, mode, fixtures, workers):
    try:
        import ray
    except ImportError as exc:
        raise ValueError("Install Ray with uv sync --locked --extra ray.") from exc
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    records = [{"index": index, "payload": json.dumps(rows)} for index, rows in work]
    workers = min(workers, len(records))
    ray.init(num_cpus=workers, include_dashboard=False, log_to_driver=False)
    try:
        from ray.data import ActorPoolStrategy, from_items

        scored = from_items(records, override_num_blocks=workers).map_batches(
            RayScorer, batch_format="numpy", batch_size=1,
            compute=ActorPoolStrategy(size=workers),
            fn_constructor_args=(mode, fixtures), num_cpus=1,
        )
        for row in scored.iter_rows():
            yield int(row["index"]), json.loads(row["result"])
    finally:
        ray.shutdown()
