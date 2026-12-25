# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Types."""

from typing import Any, Callable, Mapping, Sequence

import dataclasses
from dataclasses import dataclass
import torch
import dm_env
from dm_env import specs

Array = torch.Tensor
ArraySpec = specs.Array
ActionSpec = specs.BoundedArray
Specs = dict[str, specs.Array | ArraySpec]
SpecsTree = ArraySpec | Sequence['SpecsTree'] | dict[str, 'SpecsTree']
MetaState = dict[str, Any | None]
UpdateRuleLog = dict[str, Any]

NetworkState = dict[str, Any]
AgentOuts = dict[str, Any]
UpdateRuleOuts = dict[str, Any]
HyperParams = dict[str, torch.Tensor | float]

OptState = Any
AgentParams = Any
MetaParams = Any
MetaParamsEMA = dict[float, MetaParams]  # {decay: params}
# State that can be directly updated by update rule.
MetaState = dict[str, Any | None]
LogDict = dict[str, torch.Tensor]
RNNState = Any


# (params, state, observations, should_reset) -> (agent_out, new_state)
AgentStepFn = Callable[
    [AgentParams, NetworkState, Any, torch.Tensor | None],
    tuple[AgentOuts, NetworkState],
]
AgentUnrollFn = Callable[
    [
        AgentParams,
        NetworkState,
        Any,
        torch.Tensor | None,
    ],
    tuple[AgentOuts, NetworkState],
]
SampleActionFn = Callable[
    [int | torch.Generator, MetaParams, AgentOuts],
    tuple[Any, Any, Any],
]


@dataclass
class ValueFnConfig:
  """Value function config."""

  net: str
  net_args: dict[str, Any]
  learning_rate: float
  max_abs_update: float
  discount_factor: float
  td_lambda: float
  outer_value_cost: float
  ema_decay: float = 0.99
  ema_eps: float = 1e-6


@dataclass
class ValueState:
  params: AgentParams
  state: NetworkState
  opt_state: OptState
  adv_ema_state: 'EmaState'
  td_ema_state: 'EmaState'


@dataclass
class TransformConfig:
  source: str
  transforms: Sequence[str | Callable[[Any], torch.Tensor]]


@dataclass
class MetaNetInputOption:
  """Meta network input options."""

  base: Sequence[TransformConfig]
  action_conditional: Sequence[TransformConfig]


@dataclass(frozen=True)
class PolicyNetwork:
  """Collects useful callable transformations of underlying agent network."""

  # Functional PyTorch network calls.
  init: Callable[
      [
          int | torch.Generator,  # rng for params
          Any,  # obs
          torch.Tensor | None,  # should_reset
      ],
      tuple[AgentParams, NetworkState],
  ]
  one_step: AgentStepFn
  unroll: AgentUnrollFn


@dataclass
class EmaState:
  # The tree of first moments.
  moment1: Any
  # The tree of second moments.
  moment2: Any
  # The product of the all decays from the start of accumulating.
  decay_product: float


@dataclass
class EnvironmentTimestep:
  observation: Mapping[str, Any]
  step_type: torch.Tensor
  reward: torch.Tensor


@dataclass
class ActorTimestep:
  """Actor timestep."""

  observations: Any
  actions: Any
  rewards: Any
  discounts: Any
  agent_outs: AgentOuts
  states: NetworkState
  logits: Any

  @classmethod
  def from_rollout(cls, rollout: 'ActorRollout') -> 'ActorTimestep':
    return cls(
        observations=rollout.observations,
        actions=rollout.actions,
        rewards=rollout.rewards,
        discounts=rollout.discounts,
        agent_outs=rollout.agent_outs,
        states=rollout.states,
        logits=rollout.logits,
    )

  def to_env_timestep(self) -> 'EnvironmentTimestep':
    return EnvironmentTimestep(
        observation=self.observations,
        step_type=torch.where(
            self.discounts > 0, dm_env.StepType.MID, dm_env.StepType.LAST
        ),
        reward=self.rewards,
    )


@dataclass
class ActorRollout(ActorTimestep):
  """Stacked actor timesteps.

  Shapes: [D, O, T, B, ...] (by default; can be changed in the code).

  where:
    D: number of learner devices
    O: outer rollout length (aka, meta rollout length)
    T: trajectory length
    B: batch size
  """

  @classmethod
  def from_timestep(cls, timestep: ActorTimestep) -> 'ActorRollout':
    return cls(**{f.name: getattr(timestep, f.name) for f in dataclasses.fields(timestep)})

  def first_state(self, time_axis: int) -> NetworkState:
    from discorl.core import utils
    return utils.tree_map(lambda x: x.select(time_axis, 0), self.states)


@dataclass
class ValueOuts:
  """Value function outputs."""

  value: Any = 0.0  # Scalar value
  target_value: Any = 0.0  # Scalar target value
  rho: Any = 0.0  # Importance weight
  adv: Any = 0.0  # Advantage
  normalized_adv: Any = 0.0  # Normalised advantage
  value_target: Any = 0.0  # Value target
  td: Any = 0.0  # value_target - value
  normalized_td: Any = 0.0  # Normalised TD
  qv_adv: Any | None = None  # Q - V
  normalized_qv_adv: Any | None = None  # Normalised Q - V
  q_value: Any | None = None  # Scalar Q-value
  target_q_value: Any | None = None  # Scalar target Q-value
  q_target: Any | None = None  # Q-value target
  q_td: Any | None = None  # q_target - q_a
  normalized_q_td: Any | None = None  # Normalised q_td


@dataclass
class UpdateRuleInputs:
  """Update rule inputs."""

  observations: Any
  actions: torch.Tensor
  rewards: torch.Tensor
  is_terminal: torch.Tensor  # whether the action was terminal
  agent_out: Any
  behaviour_agent_out: AgentOuts | None = None
  value_out: ValueOuts | None = None
  # Inputs with pre-processing in update rule before meta-net (e.g. advantages)
  extra_from_rule: Any | None = None
  # HR: exact temporal discount of each variable-duration trajectory action.
  discounts: torch.Tensor | None = None

  @property
  def should_reset_mask_fwd(self) -> torch.Tensor:
    """Returns `should_reset` mask for forward RNNs."""
    # Shifts is_terminal to the right by a step, mimicking step_type.is_first().
    prepend_non_terminal = torch.zeros_like(self.is_terminal[:1])
    return torch.cat(
        (prepend_non_terminal, self.is_terminal),
        dim=0,
    )

  @property
  def should_reset_mask_bwd(self) -> torch.Tensor:
    """Returns `should_reset` mask for backward RNNs."""
    # Appends one non-terminal step, for bootstrapping.
    append_non_terminal = torch.zeros_like(self.is_terminal[:1])
    return torch.cat(
        (self.is_terminal, append_non_terminal),
        dim=0,
    )
