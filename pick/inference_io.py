"""Robot / camera I/O for running a policy trained on the pick datasets, with exactly the recording preprocessing.

    from inference_io import RigIO
    io = RigIO()                         # follower + top / wrist cameras (same defaults as pick_server.py)
    obs = io.observation()               # dict with LeRobot keys, see below
    io.send_action(action)               # 6 goal readings (same units as the dataset's "action")
    io.close()

Observation (what the recorder stored for every 30 Hz frame, to_lerobot.py):
    "observation.state"              float32 (6,)  measured joint readings, LeRobot units
    "observation.images.top camera"  uint8 (480, 640, 3) RGB, top D415 colour stream, no crop / resize / undistort
    "observation.images.wrist cam"   uint8 (480, 640, 3) RGB, wrist Innomaker U20CAM
    "task"                           e.g. "pick up the red cube for inspection", "put cube to the green plate"
Action: float32 (6,) goal readings sent to the servos (the dataset stores the commanded readings, which lead the
measured state by the servo lag of ~80-160 ms).
Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
Readings: arm joints -100..100 over the calibrated tick range (min/max stored in the servos by LeRobot's
calibration), gripper 0..100 - i.e. LeRobot's RANGE_M100_100 / RANGE_0_100 normalisation of the SO-101 follower.
Recording quirk: frames went through MJPG (quality 92) and AV1 encoding, the policy sees raw frames at inference.
"""
import time

import cv2
import numpy as np

import recorder
import rig
import vision

FPS = recorder.FPS
FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082089-if00"
CAMERAS = {"top": "serial:344223023634", "wrist": "serial:SN0001"}     # 'serial:<usb serial>', /dev path or index


class RigIO:
    def __init__(self, port=FOLLOWER, cameras=None, torque=True):
        self.cams = {v: vision.Camera(spec) for v, spec in (cameras or CAMERAS).items()}
        self.bus = rig.Bus(port)
        self.model = rig.JointModel(self.bus.calib())
        if torque:
            self.bus.torque_on()                  # holds the current pose
        t0 = time.time()
        while any(c.latest()[0] is None for c in self.cams.values()):
            if time.time() - t0 > 10:
                raise IOError("no frames from: " + ", ".join(v for v, c in self.cams.items() if c.latest()[0] is None))
            time.sleep(.05)

    def state(self):
        return self.model.readings(self.bus.positions()).astype(np.float32)

    def frames(self, max_age=1.0):
        """Latest RGB frame per camera; raises if a camera has stalled."""
        out, now = {}, time.time()
        for v, cam in self.cams.items():
            f, stamp = cam.latest()
            if f is None or now - stamp > max_age:
                raise IOError(f"camera {v} stalled")
            out[recorder.LEROBOT_KEYS[v]] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        return out

    def observation(self, task=None):
        obs = {"observation.state": self.state(), **self.frames()}
        if task is not None:
            obs["task"] = task
        return obs

    def send_action(self, action):
        """Goal readings (6,) -> servo ticks (arm clipped to +-97, gripper 0..100)."""
        self.bus.goals(self.model.ticks(np.asarray(action, float)))

    def close(self, torque_off=False):
        if torque_off:
            self.bus.torque_off()
        self.bus.close()
