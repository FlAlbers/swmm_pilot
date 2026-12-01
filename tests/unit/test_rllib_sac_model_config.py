"""Verify SAC architecture settings against constructed native RLModules."""

from dataclasses import replace

import pytest

from swmm_pilot import signal
from swmm_pilot.scenario_tools import Scenario
from swmm_pilot.training import (
    DistributedTopology,
    EvaluationConfig,
    RunConfig,
    SacConfig,
    SamplingConfig,
    TrainingSpec,
)
from swmm_pilot.training.rllib_algo_sac import (
    SacTrainingSpec,
    build_rllib_sac_config,
)


def _runtime_spec(width: int, activation: str) -> SacTrainingSpec:
    return SacTrainingSpec.from_training_spec(
        TrainingSpec(
            scenario=Scenario(
                inp_path="unused.inp",
                observation_spec=[signal.node("T1").depth],
            ),
            run=RunConfig("sac_models", "architecture", "runs/test_training"),
            algorithm=SacConfig(
                actor_hidden_layers=(width, width),
                critic_hidden_layers=(width, width),
                actor_hidden_activation=activation,
                critic_hidden_activation=activation,
                train_batch_size_per_learner=1024,
            ),
            topology=DistributedTopology.remote_only(1),
            sampling=SamplingConfig(preserve_episodes=False),
            evaluation=EvaluationConfig(interval=0),
        )
    )


@pytest.mark.parametrize("width", [64, 128, 256])
@pytest.mark.parametrize("activation", ["relu", "tanh"])
@pytest.mark.parametrize("continuous", [False, True])
def test_sac_settings_reach_instantiated_actor_and_critics(
    width: int, activation: str, continuous: bool, tmp_path,
) -> None:
    pytest.importorskip("ray.rllib.algorithms.sac")
    torch = pytest.importorskip("torch")
    gym = pytest.importorskip("gymnasium")
    import ray
    from ray.rllib.core import DEFAULT_MODULE_ID

    spec = _runtime_spec(width, activation)
    assert "actor_hiddens" not in spec.algo_config_overrides
    assert "critic_hiddens" not in spec.algo_config_overrides
    assert "actor_hidden_activation" not in spec.algo_config_overrides
    assert "critic_hidden_activation" not in spec.algo_config_overrides
    config = build_rllib_sac_config(spec, str(tmp_path))
    observation_space = gym.spaces.Box(-1.0, 1.0, (32,))
    action_space = (
        gym.spaces.Box(0.0, 1.0, (4,)) if continuous else gym.spaces.Discrete(81)
    )
    module = config.get_rl_module_spec(
        spaces={DEFAULT_MODULE_ID: (observation_space, action_space)},
        inference_only=False,
    ).build()
    activation_class = torch.nn.ReLU if activation == "relu" else torch.nn.Tanh
    for encoder in (module.pi_encoder, module.qf_encoder, module.qf_twin_encoder):
        state_encoder = (
            encoder.base_encoders["obs"]
            if continuous and encoder is not module.pi_encoder else encoder
        )
        linear_shapes = [
            (layer.in_features, layer.out_features)
            for layer in state_encoder.modules()
            if isinstance(layer, torch.nn.Linear)
        ]
        assert linear_shapes == [(32, width), (width, width)]
        assert sum(
            isinstance(layer, activation_class) for layer in state_encoder.modules()
        ) == 2
    assert not ray.is_initialized()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"critic_hidden_layers": (128, 128)}, "same encoder architecture"),
        ({"critic_hidden_activation": "tanh"}, "matching actor_hidden_activation"),
    ],
)
def test_sac_rejects_unsupported_asymmetric_architectures(changes, message, tmp_path) -> None:
    spec = replace(_runtime_spec(64, "relu"), **changes)
    with pytest.raises(ValueError, match=message):
        build_rllib_sac_config(spec, str(tmp_path))
