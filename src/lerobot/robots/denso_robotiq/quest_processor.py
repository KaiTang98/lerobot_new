import time
from lerobot.processor.core import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, RobotProcessorPipeline, IdentityProcessorStep
from lerobot.processor.converters import (
    robot_action_observation_to_transition, transition_to_robot_action,
    observation_to_transition, transition_to_observation,
)
from .core import QuestXYZMapper


class QuestDensoRobotiqStep(ProcessorStep):
    def __init__(self, config):
        self.mapper = QuestXYZMapper(gain_xyz=config.gain_xyz,
            max_offset_mm=config.max_offset_mm,deadzone_mm=config.deadzone_mm,
            debounce_s=config.trigger_debounce_s,
            initial_gripper_closed=config.initial_gripper_closed)

    def __call__(self, transition):
        result = transition.copy()
        result[TransitionKey.ACTION] = self.mapper.map(
            transition[TransitionKey.ACTION],time.monotonic_ns())
        return result

    def transform_features(self, features):
        # initial_features already uses this robot's four action features.
        return features


def make_processors(robotConfig, teleopConfig):
    if robotConfig.type != 'denso_robotiq':
        raise ValueError('This candidate launcher only supports denso_robotiq')
    if teleopConfig is None or teleopConfig.type != 'bi_quest_haptics':
        raise ValueError('This version requires Quest teleoperation, not policy inference')
    action = RobotProcessorPipeline(
        steps=[QuestDensoRobotiqStep(robotConfig)],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action)
    robot_action = RobotProcessorPipeline(steps=[IdentityProcessorStep()],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action)
    observation = RobotProcessorPipeline(steps=[IdentityProcessorStep()],
        to_transition=observation_to_transition,to_output=transition_to_observation)
    return action,robot_action,observation
