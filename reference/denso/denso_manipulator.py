import cv2
import time
import torch
import numpy as np
import socket
import json
import select
import queue
import threading

from lerobot.common.robot_devices.cameras.utils_cameras import make_cameras_from_configs
from lerobot.common.robot_devices.operators.utils_operators import make_operator_from_configs, format_array
from lerobot.common.robot_devices.robots.configs import RobotConfig
from lerobot.common.robot_devices.utils import RobotDeviceAlreadyConnectedError, RobotDeviceNotConnectedError
from lerobot.common.robot_devices.robots.intime_dll.python.api_teleoperate import api_teleoperate_sm


class DensoManipulator:
    """
    Denso manipulator robot class.
    """

    def __init__(
        self,
        config: RobotConfig,
    ):
        self.config = config
        self.robot_type = self.config.type

        # cameras
        self.cameras = make_cameras_from_configs(self.config.cameras)
        print("found camera")

        # operators
        self.fps = self.config.fps if self.config.fps is not None else 100
        self.operators = make_operator_from_configs(self.config.operators, self.fps)
        self.dof_operators = 16
        print("found operators")

        # follower arms
        self.follower_arms = self.config.follower_arms
        self.api_intime = None
        self.dof_denso = 12

        # control variables
        self.is_connected = False
        self.teleop = None
        self.logs = {}
        self.in_operation = False

        # process variables initialization for speed up the loop
        # initialize the operator command with zeros
        # self.operator_cmd = {
        #     name: np.zeros(self.dof_operators, dtype=np.float32)
        #     for name in self.operators
        # }

        self.zeros = np.zeros((480,640,3), dtype=np.uint8)
        self.client_socket = None
        self.state_queue   = queue.Queue(maxsize=1)

        self.highlights = [1]
        self.desMesh_T = np.eye(3)  # identity matrix for mesh transformation
        self.T = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")  # translation vector for mesh
        self.desMesh = torch.zeros((562, 3), dtype=torch.float16, device="cuda")  # desired mesh positions

    
    @property
    def features(self):
        return {
            "action": {
                "dtype": "float64",
                "shape": (64,),
                "names": [
                    # action A from spacemouse (8)
                    "sm_x_A", "sm_y_A", "sm_z_A", 
                    "sm_roll_A", "sm_pitch_A", "sm_yaw_A", 
                    "sm_button_A_1", "sm_button_A_2", 
                    # action B from spacemouse (8)
                    "sm_x_B", "sm_y_B", "sm_z_B", 
                    "sm_roll_B", "sm_pitch_B", "sm_yaw_B", 
                    "sm_button_B_1", "sm_button_B_2",
                    # action A from intime (POS, VEL, VELPure, FT) (24)
                    "desPos_x_A", "desPos_y_A", "desPos_z_A",
                    "desPos_roll_A", "desPos_pitch_A", "desPos_yaw_A",
                    "desVel_x_A", "desVel_y_A", "desVel_z_A",
                    "desVel_roll_A", "desVel_pitch_A", "desVel_yaw_A",
                    "desVelPure_x_A", "desVelPure_y_A", "desVelPure_z_A",
                    "desVelPure_roll_A", "desVelPure_pitch_A", "desVelPure_yaw_A",
                    "desFT_x_A", "desFT_y_A", "desFT_z_A",
                    "desFT_roll_A", "desFT_pitch_A", "desFT_yaw_A",
                    # action B from intime (POS, VEL, VELPure, FT) (24)
                    "desPos_x_B", "desPos_y_B", "desPos_z_B",
                    "desPos_roll_B", "desPos_pitch_B", "desPos_yaw_B",
                    "desVel_x_B", "desVel_y_B", "desVel_z_B",
                    "desVel_roll_B", "desVel_pitch_B", "desVel_yaw_B",
                    "desVelPure_x_B", "desVelPure_y_B", "desVelPure_z_B",
                    "desVelPure_roll_B", "desVelPure_pitch_B", "desVelPure_yaw_B",
                    "desFT_x_B", "desFT_y_B", "desFT_z_B",
                    "desFT_roll_B", "desFT_pitch_B", "desFT_yaw_B"],
            },
            "observation.state": {
                "dtype": "float64",
                "shape": (51,),
                "names": [
                    # current Pos and Vel of A in joint space (12)
                    "curPos_J1_A", "curPos_J2_A", "curPos_J3_A", 
                    "curPos_J4_A", "curPos_J5_A", "curPos_J6_A",
                    "curVel_J1_A", "curVel_J2_A", "curVel_J3_A",
                    "curVel_J4_A", "curVel_J5_A", "curVel_J6_A",
                    # current Pos, FT, Task of A in Cartesian space (13)
                    "curPos_x_A", "curPos_y_A", "curPos_z_A", 
                    "curPos_roll_A", "curPos_pitch_A", "curPos_yaw_A",
                    "curFT_x_A", "curFT_y_A", "curFT_z_A",
                    "curFT_roll_A", "curFT_pitch_A", "curFT_yaw_A",
                    "curTask_A",
                    # current Pos and Vel of B in joint space (12)
                    "curPos_J1_B", "curPos_J2_B", "curPos_J3_B", 
                    "curPos_J4_B", "curPos_J5_B", "curPos_J6_B",
                    "curVel_J1_B", "curVel_J2_B", "curVel_J3_B",
                    "curVel_J4_B", "curVel_J5_B", "curVel_J6_B",
                    # current Pos, Vel, FT, Task of B in Cartesian space (13)
                    "curPos_x_B", "curPos_y_B", "curPos_z_B", 
                    "curPos_roll_B", "curPos_pitch_B", "curPos_yaw_B",
                    "curFT_x_B", "curFT_y_B", "curFT_z_B",
                    "curFT_roll_B", "curFT_pitch_B", "curFT_yaw_B",
                    "curTask_B"
                    # mesh error
                    "mesh_error_norm"
                    ],
            },
            "observation.mesh.pose":{
                "dtype": "float16",
                "shape": (562, 3),
                "names": ["vertices", "pose"],
                "info": None,
            },
            "observation.mesh.desired":{
                "dtype": "float32",
                "shape": (562, 3),
                "names": ["vertices", "pose"],
                "info": None,
            }
        }


    @property
    def camera_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            if cam_key == "top":
                if self.config.cameras[cam_key].type == "rsl515_mesh" and cam.use_seg_depth:
                    key_rgb = f"observation.images.{cam_key}.rgb"
                    cam_ft[key_rgb] = {
                        "shape": (cam.height, cam.width, cam.channels),
                        "names": ["height", "width", "channels"],
                        "info": None,
                    }
                    key_depth = f"observation.images.{cam_key}.depth"
                    cam_ft[key_depth] = {
                        "shape": (cam.height, cam.width, cam.channels),
                        "names": ["height", "width", "channels"],
                        "info": None,
                    }
                    key_depth = f"observation.images.{cam_key}.seg_depth"
                    cam_ft[key_depth] = {
                        "shape": (224, 224, 3),
                        "names": ["height", "width", "channels"],
                        "info": None,
                    }
                    key_mesh = f"observation.images.{cam_key}.mesh_tracking"
                    cam_ft[key_mesh] = {
                        "shape": (cam.height, cam.width, cam.channels),
                        "names": ["height", "width", "channels"],
                        "info": None,
                    }
                    # key_mesh = f"observation.images.{cam_key}.mesh_desired"
                    # cam_ft[key_mesh] = {
                    #     "shape": (cam.height, cam.width, cam.channels),
                    #     "names": ["height", "width", "channels"],
                    #     "info": None,
                    # }
                else:
                    key = f"observation.images.{cam_key}"
                    cam_ft[key] = {
                        "shape": (cam.height, cam.width, cam.channels),
                        "names": ["height", "width", "channels"],
                        "info": None,
                    }
            else:
                key = f"observation.images.{cam_key}"
                cam_ft[key] = {
                    "shape": (cam.height, cam.width, cam.channels),
                    "names": ["height", "width", "channels"],
                    "info": None,
                }
        return cam_ft
    

    @property
    def has_camera(self):
        return len(self.cameras) > 0


    @property
    def num_cameras(self):
        return len(self.cameras)


    def connect(self) -> None:
        """
        Connect to the all robot devices.
        """ 
        if not self.is_connected:
            # connect to windows controller
            self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            print(f"Connecting to {self.config.server_ip}:{self.config.server_port} ...")
            robot_connected = False
            while not robot_connected:
                try: 
                    self.client_socket.connect((self.config.server_ip, self.config.server_port))
                    print("Connected to Windows server")
                    robot_connected = True
                except Exception as e:
                    print("Could not connect to Windows server:", e)
                    time.sleep(0.1)

            # make socket non-blocking so select() works
            self.client_socket.setblocking(False)
            self.is_connected = True

            # 2) start background thread to read server state at 40 Hz
            self._reader_thread = threading.Thread(
                target=self._state_reader, daemon=True
            )
            self._reader_thread.start()
        
            # connect to the cameras
            for name in self.cameras:
                self.cameras[name].connect()

            # connect to the operators
            for name in self.operators:
                self.operators[name].connect()

            self.is_connected = True


    def _state_reader(self):
        """
        Runs in its own thread: every 1/40 s wakes up,
        select()s on the socket for up to that interval,
        reads any data, splits on '\n' to get JSON messages,
        and pushes only the latest into self.state_queue.
        """
        sock   = self.client_socket
        period = 1.0 / 40.0
        buffer = ""
        last_t   = time.perf_counter()

        while self.is_connected:
            # wait up to 'period' for data
            rlist, _, _ = select.select([sock], [], [], period)
            if sock in rlist:
                try:
                    data = sock.recv(4096)
                except Exception as e:
                    print("[state_reader] recv error:", e)
                    break

                if not data:
                    # connection closed
                    print("[state_reader] server disconnected")
                    break

                buffer += data.decode("utf-8")

                # extract full lines
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        print("[state_reader] bad JSON:", line)
                        continue

                    # compute frequency
                    now = time.perf_counter()
                    dt  = now - last_t
                    last_t = now
                    freq = 1.0 / dt if dt > 0 else float('inf')

                    robot_state = {}
                    robot_state["timestamp"] = msg.get("timestamp", {})
                    robot_state["r_state_A"] = np.array(msg.get("r_state_A", {}), dtype=np.float64)
                    robot_state["r_state_B"] = np.array(msg.get("r_state_B", []), dtype=np.float64)
                    robot_state["r_action_A"] = np.array(msg.get("r_action_A", []), dtype=np.float64)
                    robot_state["r_action_B"] = np.array(msg.get("r_action_B", []), dtype=np.float64)

                    # push into queue, discarding any old message
                    try:
                        self.state_queue.put_nowait(robot_state)
                    except queue.Full:
                        _ = self.state_queue.get_nowait()
                        self.state_queue.put_nowait(robot_state)

        # cleanup on exit
        self.is_connected = False
        sock.close()


    def run_calibration(self):
        print("no calibration required for denso manipulator.")
        pass


    def teleop_step(
            self, record_data=False,
        ) -> None | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Teleoperation step.
        """
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "ManipulatorRobot is not connected. You need to run `robot.connect()`."
            )
        
        t_0 = time.perf_counter()
        # get the operator commands from the operators and write to the intime api
        operator_cmd = {}
        before_read_t = time.perf_counter()
        operator_cmd['sm_A'] = self.operators['sm_A'].read()
        operator_cmd['sm_B'] = self.operators['sm_B'].read()
        action_A = np.array(operator_cmd["sm_A"][0:6], dtype=np.float64)
        button_A = np.array(operator_cmd["sm_A"][6:8], dtype=np.int32)
        action_B = np.array(operator_cmd["sm_B"][0:6], dtype=np.float64)
        button_B = np.array(operator_cmd["sm_B"][6:8], dtype=np.int32)

        # packaging to json
        payload = {
                    "timestamp": time.time(),
                    "task": "teleoperation",
                    "sm_A": {
                        "action": action_A.tolist(),
                        "button": button_A.tolist()
                    },
                    "sm_B": {
                        "action": action_B.tolist(),
                        "button": button_B.tolist()
                    }
                }
        message = json.dumps(payload) + "\n"

        try:
            self.client_socket.sendall(message.encode('utf-8'))
        except Exception as e:
            print("Error sending data:", e)
        self.logs[f"control_dt_s"] = time.perf_counter() - before_read_t
        t_1 = time.perf_counter()

        # Early exit when recording data is not requested
        if not record_data:
            return
        
        # save robot state
        robot_state = {}
        while True:
            try:
                robot_state = self.state_queue.get(timeout=1.0)
                break
            except queue.Empty:
                continue
        t_2 = time.perf_counter()

        # Create action by concatenating the operator action
        action = []
        # read all from the robots
        for name in self.operators:
            if name in operator_cmd:
                action.append(operator_cmd[name])
        action.append(robot_state["r_action_A"])
        action.append(robot_state["r_action_B"])
        action = np.concatenate(action)
        action = torch.from_numpy(action)

        # Create state by concatenating follower current position
        state = []
        state.append(robot_state["r_state_A"])
        state.append(robot_state["r_state_B"])
        state = np.concatenate(state)
        state = torch.from_numpy(state)
        t_3 = time.perf_counter()

        # Capture images from cameras
        images = {}
        for name in self.cameras:
            before_read_t = time.perf_counter()
            
            result = self.cameras[name].async_read()
            if self.config.cameras["top"].type == "rsl515_mesh" and self.cameras[name].use_seg_depth:
                color_img, depth_map, mesh_track, mesh_pos, seg_depth, mesh_error = result
                images[name] = (color_img.clone(), depth_map.clone(), mesh_track.clone(), seg_depth.clone())
                mesh = mesh_pos.clone()
                seg_depth_visual = seg_depth.clone()
                self.logs[f"mesh_predict_camera_{name}_dt_s"] = self.cameras[name].logs["mesh_predict_delta_timestamp_s"]
            else:
                images[name] = torch.from_numpy(result)

            self.logs[f"read_camera_{name}_dt_s"] = self.cameras[name].logs["delta_timestamp_s"]
            self.logs[f"async_read_camera_{name}_dt_s"] = time.perf_counter() - before_read_t

        # Create observation and action dictionaries    
        obs_dict, action_dict = {}, {}
        obs_dict["observation.state"] = torch.cat((state.cpu(), mesh_error.cpu().unsqueeze(0)))
        obs_dict["observation.mesh.pose"] = mesh
        obs_dict["observation.mesh.desired"] = self.desMesh.clone()
        action_dict["action"] = action
        for name in self.cameras:
            if name == "top":
                if self.config.cameras[name].type == "rsl515_mesh" and self.cameras[name].use_seg_depth:
                    obs_dict[f"observation.images.{name}.rgb"] = images[name][0]
                    obs_dict[f"observation.images.{name}.depth"] = images[name][1]
                    obs_dict[f"observation.images.{name}.mesh_tracking"] = images[name][2]
                    obs_dict[f"observation.images.{name}.seg_depth"] = images[name][3]
                else:
                    obs_dict[f"observation.images.{name}"] = images[name]
                    print("I am here doing the cloning.")
            else:
                obs_dict[f"observation.images.{name}"] = images[name]
        t_4 = time.perf_counter()
        t_all = time.perf_counter() - t_0
        # print(
        #     f"fps: {1.0/t_all:.2f}, "
        #     f"send action: {(t_1-t_0)/t_all:.2f}, "
        #     f"read state: {(t_2-t_1)/t_all:.2f}, "
        #     f"log s and a: {(t_3-t_2)/t_all:.2f}, "
        #     f"read and log image: {(t_4-t_3)/t_all:.2f}"
        # )

        # print(f"\033[32mThe first desired vertex position is {self.desMesh[0,:]}\033[0m")
        # print(f"\033[32mThe third desired vertex position is {self.desMesh[2,:]}\033[0m")
        # print(f"\033[32mThe tenth desired vertex position is {self.desMesh[9,:]}\033[0m")

        # print(f"\033[32mThe first real vertex position is {mesh[0,:]}\033[0m")
        # print(f"\033[32mThe third real vertex position is {mesh[2,:]}\033[0m")
        # print(f"\033[32mThe tenth real vertex position is {mesh[9,:]}\033[0m")

        return obs_dict, action_dict, seg_depth_visual

    def capture_observation(self):
        """ 
        Capture observation from the robot devices.
        """
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "ManipulatorRobot is not connected. You need to run `robot.connect()`."
            )
        
        # read all from the followers
        before_read_t = time.perf_counter()
        robot_state = {}
        while True:
            try:
                robot_state = self.state_queue.get(timeout=1.0)
                break
            except queue.Empty:
                continue
        self.logs[f"read_info_dt_s"] = time.perf_counter() - before_read_t

        # Create state by concatenating follower current position
        state = []
        state.append(robot_state["r_state_A"])
        state.append(robot_state["r_state_B"])
        state = np.concatenate(state)
        state = torch.from_numpy(state)

        # Capture images from cameras
        images = {}
        for name in self.cameras:
            before_read_t = time.perf_counter()
            result = self.cameras[name].async_read()

            if self.config.cameras["top"].type == "rsl515_mesh" and self.cameras[name].use_seg_depth:
                color_img, depth_map, mesh_track, mesh_pos, seg_depth, mesh_error = result
                images[name] = (color_img.clone(), depth_map.clone(), mesh_track.clone(), seg_depth.clone())
                mesh = mesh_pos.clone()
                seg_depth_visual = seg_depth.clone()
                self.logs[f"mesh_predict_camera_{name}_dt_s"] = self.cameras[name].logs["mesh_predict_delta_timestamp_s"]
            else:
                images[name] = torch.from_numpy(result)
            self.logs[f"read_camera_{name}_dt_s"] = self.cameras[name].logs["delta_timestamp_s"]
            self.logs[f"async_read_camera_{name}_dt_s"] = time.perf_counter() - before_read_t

        # Create observation and action dictionaries    
        obs_dict = {}
        obs_dict["observation.state"] = torch.cat((state.cpu(), mesh_error.cpu().unsqueeze(0)))
        obs_dict["observation.mesh.pose"] = mesh
        obs_dict["observation.mesh.desired"] = self.desMesh
        for name in self.cameras:
            if name == "top":
                if self.config.cameras[name].type == "rsl515_mesh" and self.cameras[name].use_seg_depth:
                    obs_dict[f"observation.images.{name}.rgb"] = images[name][0]
                    obs_dict[f"observation.images.{name}.depth"] = images[name][1]
                    obs_dict[f"observation.images.{name}.mesh_tracking"] = images[name][2]
                    obs_dict[f"observation.images.{name}.seg_depth"] = images[name][3]
                else:
                    obs_dict[f"observation.images.{name}"] = images[name]
            else:
                obs_dict[f"observation.images.{name}"] = images[name]

        return obs_dict, seg_depth_visual

    def send_action(self, action):
        if not self.is_connected:
            raise RobotDeviceNotConnectedError(
                "ManipulatorRobot is not connected. You need to run `robot.connect()`."
            )
        action_A = np.array([action[0], action[1], 0, 0, 0, action[2]], dtype=np.float64)
        desFz_A = action[3]
        action_B = np.array([action[4], action[5], 0, 0, 0, action[6]], dtype=np.float64)
        desFz_B = action[7]

        # packaging to json
        payload = {
                    "timestamp": time.time(),
                    "task": "inference",
                    "sm_A": {
                        "action": action_A.tolist(),
                        "desFz_A": desFz_A.tolist()
                    },
                    "sm_B": {
                        "action": action_B.tolist(),
                        "desFz_B": desFz_B.tolist()
                    }
                }
        message = json.dumps(payload) + "\n"

        try:
            self.client_socket.sendall(message.encode('utf-8'))
        except Exception as e:
            print("Error sending data:", e)

        return action

    def disconnect(self):
        """
        Disconnect from intime denso by initializing everything
        """
        #TODO(Kai): disconnect the denso manipulator

        for name in self.operators:
            self.operators[name].disconnect()

        for name in self.cameras:
            self.cameras[name].disconnect()

        self.client_socket.close()

        self.is_connected = False
        pass    

    def __del__(self):
        if getattr(self, "is_connected", False):
            self.disconnect()