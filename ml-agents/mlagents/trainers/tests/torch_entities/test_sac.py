import pytest
from mlagents.torch_utils import torch

from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.buffer import BufferKey, RewardSignalUtil
from mlagents.trainers.trainer.trainer_factory import TrainerFactory  # noqa F401
from mlagents.trainers.sac.optimizer_torch import TorchSACOptimizer
from mlagents.trainers.sac.trainer import SACTrainer
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.torch_entities.networks import SimpleActor
from mlagents.trainers.torch_entities.action_log_probs import ActionLogProbs
from mlagents.trainers.tests import mock_brain as mb
from mlagents.trainers.settings import NetworkSettings, TrainerSettings
from mlagents.trainers.tests.dummy_config import (  # noqa: F401
    sac_dummy_config,
    curiosity_dummy_config,
)


@pytest.fixture
def dummy_config():
    return sac_dummy_config()


VECTOR_ACTION_SPACE = 2
VECTOR_OBS_SPACE = 8
DISCRETE_ACTION_SPACE = [3, 3, 3, 2]
BUFFER_INIT_SAMPLES = 64
NUM_AGENTS = 12


def create_sac_optimizer_mock(dummy_config, use_rnn, use_discrete, use_visual):
    mock_brain = mb.setup_test_behavior_specs(
        use_discrete,
        use_visual,
        vector_action_space=DISCRETE_ACTION_SPACE
        if use_discrete
        else VECTOR_ACTION_SPACE,
        vector_obs_space=VECTOR_OBS_SPACE if not use_visual else 0,
    )
    trainer_settings = dummy_config
    trainer_settings.network_settings.memory = (
        NetworkSettings.MemorySettings(sequence_length=16, memory_size=12)
        if use_rnn
        else None
    )
    actor_kwargs = {
        "conditional_sigma": False,
        "tanh_squash": False,
    }
    policy = TorchPolicy(
        0, mock_brain, trainer_settings.network_settings, SimpleActor, actor_kwargs
    )
    optimizer = TorchSACOptimizer(policy, trainer_settings)
    return optimizer


def create_sac_trainer(
    dummy_config: TrainerSettings, use_rnn: bool = False
) -> SACTrainer:
    mock_behavior_spec = mb.setup_test_behavior_specs(
        True,
        False,
        vector_action_space=DISCRETE_ACTION_SPACE,
        vector_obs_space=VECTOR_OBS_SPACE,
    )
    trainer_settings = dummy_config
    trainer_settings.network_settings.memory = (
        NetworkSettings.MemorySettings(sequence_length=16, memory_size=12)
        if use_rnn
        else None
    )
    trainer = SACTrainer("test", 1, trainer_settings, True, False, 0, "0")
    parsed_behavior_id = BehaviorIdentifiers.from_name_behavior_id("test")
    policy = trainer.create_policy(parsed_behavior_id, mock_behavior_spec)
    trainer.add_policy(parsed_behavior_id, policy)
    return trainer


@pytest.mark.parametrize("discrete", [True, False], ids=["discrete", "continuous"])
@pytest.mark.parametrize("visual", [True, False], ids=["visual", "vector"])
@pytest.mark.parametrize("rnn", [True, False], ids=["rnn", "no_rnn"])
def test_sac_optimizer_update(dummy_config, rnn, visual, discrete):
    torch.manual_seed(0)
    # Test evaluate
    optimizer = create_sac_optimizer_mock(
        dummy_config, use_rnn=rnn, use_discrete=discrete, use_visual=visual
    )
    # Test update
    update_buffer = mb.simulate_rollout(
        BUFFER_INIT_SAMPLES, optimizer.policy.behavior_spec, memory_size=12
    )
    # Mock out reward signal eval
    update_buffer[RewardSignalUtil.rewards_key("extrinsic")] = update_buffer[
        BufferKey.ENVIRONMENT_REWARDS
    ]
    # Mock out value memories
    update_buffer[BufferKey.CRITIC_MEMORY] = update_buffer[BufferKey.MEMORY]
    return_stats = optimizer.update(
        update_buffer,
        num_sequences=update_buffer.num_experiences // optimizer.policy.sequence_length,
    )
    # Make sure we have the right stats
    required_stats = [
        "Losses/Policy Loss",
        "Losses/Value Loss",
        "Losses/Q1 Loss",
        "Losses/Q2 Loss",
        "Policy/Continuous Entropy Coeff",
        "Policy/Discrete Entropy Coeff",
        "Policy/Learning Rate",
    ]
    for stat in required_stats:
        assert stat in return_stats.keys()


@pytest.mark.parametrize("discrete", [True, False], ids=["discrete", "continuous"])
def test_sac_update_reward_signals(
    dummy_config, curiosity_dummy_config, discrete  # noqa: F811
):
    # Add a Curiosity module
    dummy_config.reward_signals = curiosity_dummy_config
    optimizer = create_sac_optimizer_mock(
        dummy_config, use_rnn=False, use_discrete=discrete, use_visual=False
    )

    # Test update, while removing PPO-specific buffer elements.
    update_buffer = mb.simulate_rollout(
        BUFFER_INIT_SAMPLES, optimizer.policy.behavior_spec
    )

    # Mock out reward signal eval
    update_buffer[RewardSignalUtil.rewards_key("extrinsic")] = update_buffer[
        BufferKey.ENVIRONMENT_REWARDS
    ]
    update_buffer[RewardSignalUtil.rewards_key("curiosity")] = update_buffer[
        BufferKey.ENVIRONMENT_REWARDS
    ]
    return_stats = optimizer.update_reward_signals(update_buffer)
    required_stats = ["Losses/Curiosity Forward Loss", "Losses/Curiosity Inverse Loss"]
    for stat in required_stats:
        assert stat in return_stats.keys()


def test_sac_buffer_truncate(dummy_config: TrainerSettings) -> None:
    # Weird buffer size that isn't a multiple of the sequence length
    dummy_config.hyperparameters.buffer_size = 1234
    sac_trainer = create_sac_trainer(dummy_config, use_rnn=True)
    sac_trainer.update_buffer = mb.simulate_rollout(
        2000, sac_trainer.policy.behavior_spec
    )
    sac_trainer._update_policy()
    # Make sure buffer has been truncated properly
    max_buffer_size = dummy_config.hyperparameters.buffer_size
    assert sac_trainer.update_buffer.num_experiences < max_buffer_size
    assert (
        sac_trainer.update_buffer.num_experiences % sac_trainer.policy.sequence_length
        == 0
    )


def test_sac_value_loss_hybrid_entropy_bonus(dummy_config):
    # The soft value target is V = E[min Q] + alpha_d * H(pi_d) - alpha_c * log pi_c
    torch.manual_seed(0)
    behavior_spec = mb.setup_test_hybrid_behavior_specs(
        continuous_action_space=2, discrete_action_space=[3], vector_obs_space=4
    )
    policy = TorchPolicy(
        0,
        behavior_spec,
        dummy_config.network_settings,
        SimpleActor,
        {"conditional_sigma": False, "tanh_squash": False},
    )
    optimizer = TorchSACOptimizer(policy, dummy_config)
    with torch.no_grad():
        optimizer._log_ent_coef.continuous.fill_(0.0)
        optimizer._log_ent_coef.discrete.fill_(0.0)
    batch_size = 5
    cont_log_probs = torch.randn(batch_size, 2) - 1.0
    disc_log_probs = torch.log_softmax(torch.randn(batch_size, 3), dim=1)
    log_probs = ActionLogProbs(
        cont_log_probs, [disc_log_probs[:, :1]], [disc_log_probs]
    )
    q1p_out = {"extrinsic": torch.randn(batch_size, 3)}
    q2p_out = {"extrinsic": torch.randn(batch_size, 3)}
    values = {"extrinsic": torch.zeros(batch_size)}
    masks = torch.ones(batch_size, dtype=torch.bool)

    disc_probs = disc_log_probs.exp()
    min_q = torch.min(
        (q1p_out["extrinsic"] * disc_probs).sum(dim=1),
        (q2p_out["extrinsic"] * disc_probs).sum(dim=1),
    )
    v_target = (
        min_q - (disc_probs * disc_log_probs).sum(dim=1) - cont_log_probs.sum(dim=1)
    )
    expected = 0.5 * torch.mean((values["extrinsic"] - v_target) ** 2)

    value_loss = optimizer.sac_value_loss(log_probs, values, q1p_out, q2p_out, masks)
    assert value_loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_sac_q_and_value_loss_ignore_masked_steps(dummy_config):
    torch.manual_seed(0)
    optimizer = create_sac_optimizer_mock(
        dummy_config, use_rnn=False, use_discrete=False, use_visual=False
    )
    batch_size = 6
    q1 = {"extrinsic": torch.randn(batch_size)}
    q2 = {"extrinsic": torch.randn(batch_size)}
    target_values = {"extrinsic": torch.randn(batch_size)}
    rewards = {"extrinsic": torch.randn(batch_size)}
    dones = torch.zeros(batch_size)
    masks = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)

    q1_loss, q2_loss = optimizer.sac_q_loss(
        q1, q2, target_values, dones, rewards, masks
    )
    backup = rewards["extrinsic"] + optimizer.gammas[0] * target_values["extrinsic"]
    expected_q1 = 0.5 * ((backup - q1["extrinsic"]) ** 2)[masks].mean()
    expected_q2 = 0.5 * ((backup - q2["extrinsic"]) ** 2)[masks].mean()
    assert q1_loss.item() == pytest.approx(expected_q1.item(), rel=1e-5)
    assert q2_loss.item() == pytest.approx(expected_q2.item(), rel=1e-5)

    cont_log_probs = torch.randn(batch_size, VECTOR_ACTION_SPACE)
    log_probs = ActionLogProbs(cont_log_probs, None, None)
    values = {"extrinsic": torch.randn(batch_size)}
    value_loss = optimizer.sac_value_loss(log_probs, values, q1, q2, masks)
    ent_coef = optimizer._log_ent_coef.continuous.exp().detach()
    v_target = torch.min(q1["extrinsic"], q2["extrinsic"]) - ent_coef * torch.sum(
        cont_log_probs, dim=1
    )
    expected_value = 0.5 * ((values["extrinsic"] - v_target) ** 2)[masks].mean()
    assert value_loss.item() == pytest.approx(expected_value.item(), rel=1e-5)


if __name__ == "__main__":
    pytest.main()
