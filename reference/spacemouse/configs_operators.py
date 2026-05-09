import abc
from dataclasses import dataclass

import draccus

@dataclass
class OperatorConfig(draccus.ChoiceRegistry, abc.ABC):
    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)
    

@OperatorConfig.register_subclass("spacemouse")
@dataclass
class SpacemouseConfig(OperatorConfig):
    device_path: str
    fps: int | None = None

