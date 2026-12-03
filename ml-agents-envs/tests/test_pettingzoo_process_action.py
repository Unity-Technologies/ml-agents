import numpy as np

from mlagents_envs.base_env import (
    ActionSpec,
    ActionTuple,
    BaseEnv,
    BehaviorMapping,
    BehaviorSpec,
    DecisionSteps,
    DimensionProperty,
    ObservationSpec,
    ObservationType,
    TerminalSteps,
)
from mlagents_envs.envs.unity_aec_env import UnityAECEnv
from mlagents_envs.envs.unity_parallel_env import UnityParallelEnv
from mlagents_envs.side_channel.side_channel_manager import SideChannelManager


def _obs_spec():
    return ObservationSpec(
        shape=(1,),
        dimension_property=(DimensionProperty.UNSPECIFIED,),
        observation_type=ObservationType.DEFAULT,
        name="obs",
    )


class RecordingEnv(BaseEnv):
    """Minimal BaseEnv that records ActionTuples passed to set_actions."""

    def __init__(self, behavior_name, action_spec, n_agents=1):
        self.behavior_name = behavior_name
        self.action_spec = action_spec
        self.n_agents = n_agents
        self._spec = BehaviorSpec([_obs_spec()], action_spec)
        self._side_channel_manager = SideChannelManager([])
        self.recorded = {}

    @property
    def behavior_specs(self):
        return BehaviorMapping({self.behavior_name: self._spec})

    def set_actions(self, behavior_name, action):
        continuous = (
            None if action.continuous is None else np.array(action.continuous, copy=True)
        )
        discrete = (
            None if action.discrete is None else np.array(action.discrete, copy=True)
        )
        self.recorded[behavior_name] = ActionTuple(continuous=continuous, discrete=discrete)

    def set_action_for_agent(self, behavior_name, agent_id, action):
        pass

    def get_steps(self, behavior_name):
        n = self.n_agents
        obs = [np.zeros((n, 1), dtype=np.float32)]
        reward = np.zeros(n, dtype=np.float32)
        agent_id = np.arange(n, dtype=np.int32)
        group_id = np.zeros(n, dtype=np.int32)
        group_reward = np.zeros(n, dtype=np.float32)
        decision = DecisionSteps(obs, reward, agent_id, None, group_id, group_reward)
        return decision, TerminalSteps.empty(self._spec)

    def step(self):
        pass

    def reset(self):
        pass

    def close(self):
        pass


def _agent_ids(env, n=None):
    agents = list(env.agents)
    if n is not None:
        assert len(agents) >= n
        return agents[:n]
    return agents


def test_parallel_multicontinuous_action_is_not_broadcast():
    unity_env = RecordingEnv("cont2", ActionSpec(2, ()))
    env = UnityParallelEnv(unity_env)
    env.reset()
    agent = _agent_ids(env, 1)[0]

    env.step({agent: np.array([0.1, -0.2], dtype=np.float32)})

    recorded = unity_env.recorded["cont2"].continuous
    np.testing.assert_array_almost_equal(recorded, [[0.1, -0.2]])


def test_parallel_multidiscrete_action_is_not_broadcast():
    unity_env = RecordingEnv("disc2", ActionSpec(0, (2, 2)))
    env = UnityParallelEnv(unity_env)
    env.reset()
    agent = _agent_ids(env, 1)[0]

    env.step({agent: np.array([0, 1], dtype=np.int32)})

    recorded = unity_env.recorded["disc2"].discrete
    np.testing.assert_array_equal(recorded, [[0, 1]])


def test_parallel_hybrid_action_is_not_broadcast():
    unity_env = RecordingEnv("hybrid", ActionSpec(2, (2, 2)))
    env = UnityParallelEnv(unity_env)
    env.reset()
    agent = _agent_ids(env, 1)[0]

    env.step({agent: (np.array([0.1, -0.2], dtype=np.float32), np.array([0, 1], dtype=np.int32))})

    recorded = unity_env.recorded["hybrid"]
    np.testing.assert_array_almost_equal(recorded.continuous, [[0.1, -0.2]])
    np.testing.assert_array_equal(recorded.discrete, [[0, 1]])


def test_aec_multicontinuous_action_is_not_broadcast():
    unity_env = RecordingEnv("cont2", ActionSpec(2, ()))
    env = UnityAECEnv(unity_env)
    env.reset()

    env.step(np.array([0.1, -0.2], dtype=np.float32))

    recorded = unity_env.recorded["cont2"].continuous
    np.testing.assert_array_almost_equal(recorded, [[0.1, -0.2]])


def test_parallel_single_dimension_actions_still_work():
    unity_env = RecordingEnv("cont1", ActionSpec(1, ()))
    env = UnityParallelEnv(unity_env)
    env.reset()
    agent = _agent_ids(env, 1)[0]

    env.step({agent: np.array([0.5], dtype=np.float32)})

    recorded = unity_env.recorded["cont1"].continuous
    np.testing.assert_array_almost_equal(recorded, [[0.5]])


def test_parallel_discrete_action_still_works():
    unity_env = RecordingEnv("disc1", ActionSpec(0, (3,)))
    env = UnityParallelEnv(unity_env)
    env.reset()
    agent = _agent_ids(env, 1)[0]

    env.step({agent: 2})

    recorded = unity_env.recorded["disc1"].discrete
    np.testing.assert_array_equal(recorded, [[2]])


def test_parallel_multi_agent_rows_are_independent():
    unity_env = RecordingEnv("cont2", ActionSpec(2, ()), n_agents=2)
    env = UnityParallelEnv(unity_env)
    env.reset()
    agents = _agent_ids(env, 2)

    env.step(
        {
            agents[0]: np.array([0.1, -0.2], dtype=np.float32),
            agents[1]: np.array([-0.3, 0.4], dtype=np.float32),
        }
    )

    recorded = unity_env.recorded["cont2"].continuous
    np.testing.assert_array_almost_equal(recorded, [[0.1, -0.2], [-0.3, 0.4]])
