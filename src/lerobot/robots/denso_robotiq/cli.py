"""Package entry point. Never opens devices in check mode."""
import argparse
import importlib
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'teleoperate', 'record'))
    args, rest = parser.parse_known_args()
    if any(x.startswith('--policy') for x in rest):
        parser.error('Policy inference is outside this teleoperation candidate')
    from . import register
    Config, Robot = register()
    if args.mode == 'check':
        if rest:
            parser.error('check takes no additional arguments')
        config = Config()
        print('Registered type:', config.type)
        print('Class:', Robot.__module__ + '.' + Robot.__name__)
        print('hardware_enabled:', config.hardware_enabled)
        print('No robot constructed; no camera, TCP, serial, activation or calibration opened.')
        return
    from .quest_processor import make_processors
    name = 'lerobot.scripts.lerobot_' + ('teleoperate' if args.mode == 'teleoperate' else 'record')
    module = importlib.import_module(name)

    def factory(robotConfig, teleopConfig):
        if args.mode == 'record' and not robotConfig.diagnostics_path:
            raise ValueError('Recording requires a NEW diagnostics_path for reference/timing metadata')
        return make_processors(robotConfig, teleopConfig)

    module.make_teleop_robot_processors = factory
    sys.argv = [name, *rest]
    module.main()


if __name__ == '__main__':
    main()
