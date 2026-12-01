from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from swmm_pilot.env.swmm_gym import FloodState, SwmmGym
from swmm_pilot.orchestration.backends.direct_executor.models import DirectExecutorJobResult
from swmm_pilot.orchestration.backends.direct_executor.outputs import _build_event_metric_row
from swmm_pilot.legacy_rewards import FloodAndCsoDeltaRewardWithActionPenalty


def _node(flooding_volume: float) -> SimpleNamespace:
    return SimpleNamespace(statistics={"flooding_volume": flooding_volume})


def test_flood_and_cso_delta_reward_uses_2_to_1_weighting() -> None:
    reward_fn = FloodAndCsoDeltaRewardWithActionPenalty(
        ("CSO1",),
        scale=1000.0,
        cso_weight=1.0,
        flood_weight=2.0,
        action_delta_weight=0.0,
    )

    reward_1, extras_1 = reward_fn(
        {
            "step": 1,
            "nodes": {"CSO1": _node(1.0), "N1": _node(4.0)},
            "total_flood_vol": 5.0,
            "action": [0.0],
            "prev_action": [0.0],
        }
    )
    reward_2, extras_2 = reward_fn(
        {
            "step": 2,
            "nodes": {"CSO1": _node(1.5), "N1": _node(5.5)},
            "total_flood_vol": 7.0,
            "action": [0.0],
            "prev_action": [0.0],
        }
    )

    assert reward_1 == -0.009
    assert extras_1["cso_volume"] == 1.0
    assert extras_1["non_cso_flood_volume"] == 4.0
    assert reward_2 == -0.0035
    assert extras_2["cso_volume_delta"] == 0.5
    assert extras_2["non_cso_flood_volume_delta"] == 1.5


def test_flood_and_cso_delta_reward_fallback_uses_non_cso_nodes_not_total_minus_cso() -> None:
    reward_fn = FloodAndCsoDeltaRewardWithActionPenalty(
        ("CSO1",),
        scale=1000.0,
        cso_weight=1.0,
        flood_weight=2.0,
        action_delta_weight=0.0,
    )

    reward, extras = reward_fn(
        {
            "step": 1,
            "nodes": {"CSO1": _node(5.0), "N1": _node(0.0), "N2": _node(0.2)},
            "total_flood_vol": 9.0,
            "action": [0.0],
            "prev_action": [0.0],
        }
    )

    assert reward == -0.0054
    assert extras["cso_volume"] == 5.0
    assert extras["non_cso_flood_volume"] == 0.2


def test_swmm_gym_non_cso_flood_metric_uses_non_cso_nodes_not_system_total_residual() -> None:
    env = SwmmGym.__new__(SwmmGym)
    env._nodes = {"CSO1": _node(5.0), "N1": _node(0.0), "N2": _node(0.2)}
    env._all_node_ids = ("CSO1", "N1", "N2")
    env.cso_node_ids = ("CSO1",)
    env._system_stats = SimpleNamespace(routing_stats={"flooding": 9.0})
    env._flood_state = FloodState()
    env.obs_nodes = ()
    env.log_observation_node_ids = ()
    env._compute_total_flood_rate = lambda: 0.0

    env._update_flood_metrics(reset=True)

    assert env._flood_state.total_volume == 9.0
    assert env._flood_state.cso_volume == 5.0
    assert env._flood_state.non_cso_volume == 0.2
    assert env._flood_state.delta_non_cso_volume == 0.0


def test_direct_executor_event_metrics_include_cso_and_non_cso_flood_columns(tmp_path: Path) -> None:
    env_dir = tmp_path / "artifacts"
    env_dir.mkdir(parents=True)
    csv_path = env_dir / "episode_eval_20000101_0000.csv"
    csv_path.write_text(
        "\n".join(
            [
                "step,swmm_time,total_flood_vol,delta_total_flood_vol,cso_flood_vol,delta_cso_flood_vol,non_cso_flood_vol,delta_non_cso_flood_vol",
                "1,2000-01-01 00:00:00,1.0,0.0,0.2,0.0,0.8,0.0",
                "2,2000-01-01 00:05:00,2.5,1.5,0.7,0.5,1.8,1.0",
            ]
        ),
        encoding="utf-8",
    )

    row = _build_event_metric_row(
        DirectExecutorJobResult(
            episode_id="ep_0001",
            status="completed",
            reward=1.0,
            steps=2,
            terminated=True,
            truncated=False,
            run_id="run_id",
            job_id=None,
            task_id=None,
            shard_index=None,
            num_shards=None,
            worker_index=0,
            env_index=0,
            event_id="eval_20000101_0000",
            seed=None,
            output_dir=str(tmp_path),
            env_artifact_dir=str(env_dir),
        )
    )

    assert row is not None
    assert row["final_cso_flood_vol"] == 0.7
    assert row["peak_cso_flood_vol"] == 0.7
    assert row["delta_cso_flood_sum"] == 0.5
    assert row["final_non_cso_flood_vol"] == 1.8
    assert row["peak_non_cso_flood_vol"] == 1.8
    assert row["delta_non_cso_flood_sum"] == 1.0
