"""Production bandit modules, loaded without the backend app package.

`src.bandit/__init__.py` imports the engine, which pulls in the logger and the
database stack. The simulation only needs the pure modules (question pool,
context builder, segment classifier), so they are loaded straight from their
files. This keeps the simulation in sync with production without its
dependencies.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

BANDIT_DIR = Path("src/contextual_bandit_dataset/bandit")
_PACKAGE = "_bandit_core"


def _load(name: str) -> types.ModuleType:
    full_name = f"{_PACKAGE}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, BANDIT_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {full_name} from {BANDIT_DIR / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


if _PACKAGE not in sys.modules:
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(BANDIT_DIR)]
    sys.modules[_PACKAGE] = package

segmentation = _load("segmentation")
arms = _load("arms")
context = _load("context")
policies = _load("policies")
reward = _load("reward")

QUESTION_POOL = arms.QUESTION_POOL
NULL_ARM_ID = arms.NULL_ARM_ID
ARMS_BY_ID = arms.ARMS_BY_ID
ARM_IDS = arms.ARM_IDS
ASKABLE_ARM_IDS = arms.ASKABLE_ARM_IDS
Arm = arms.Arm
get_arm = arms.get_arm
eligible_arm_ids = arms.eligible_arm_ids

CONTEXT_DIM = context.CONTEXT_DIM
FEATURE_NAMES = context.FEATURE_NAMES
BanditContext = context.BanditContext
build_context = context.build_context

SEGMENTS = segmentation.SEGMENTS
SegmentProfile = segmentation.SegmentProfile
classify = segmentation.classify

POLICIES = policies.POLICIES
ArmState = policies.ArmState
ArmScore = policies.ArmScore
score_linucb = policies.score_linucb
score_thompson = policies.score_thompson
adaptive_exploration = policies.adaptive_exploration

DEFAULT_WEIGHTS = reward.DEFAULT_WEIGHTS
RewardSignal = reward.RewardSignal
compute_reward = reward.compute_reward
engagement_from_events = reward.engagement_from_events
