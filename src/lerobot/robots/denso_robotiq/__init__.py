"""Review candidate; importing this package does not open devices."""


def register():
    from .config_denso_robotiq import DensoRobotiqConfig
    from .denso_robotiq import DensoRobotiq
    return DensoRobotiqConfig, DensoRobotiq


def __getattr__(name):
    if name in ('DensoRobotiqConfig', 'DensoRobotiq'):
        return register()[name == 'DensoRobotiq']
    raise AttributeError(name)
