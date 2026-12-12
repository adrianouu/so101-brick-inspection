"""Read-only access to SO-101 Feetech STS3215 buses: positions + the LeRobot calibration stored in the servos.

LeRobot writes Homing_Offset and Min/Max_Position_Limit into each servo when calibrating, so the dataset's
normalised readings can be recomputed from the bus: arm joints RANGE_M100_100, gripper RANGE_0_100.
"""
import scservo_sdk as scs

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REG = {"min": (9, 2), "max": (11, 2), "homing": (31, 2), "torque": (40, 1), "pos": (56, 2)}


class Bus:
    def __init__(self, port, baud=1_000_000):
        self.ph = scs.PortHandler(port)
        self.pk = scs.PacketHandler(0)
        assert self.ph.openPort() and self.ph.setBaudRate(baud), f"cannot open {port}"

    def read(self, sid, reg):
        addr, n = REG[reg]
        f = self.pk.read1ByteTxRx if n == 1 else self.pk.read2ByteTxRx
        v, res, err = f(self.ph, sid, addr)
        if res != scs.COMM_SUCCESS:
            raise IOError(f"id {sid} {reg}: {self.pk.getTxRxResult(res)}")
        if reg == "homing" and v & (1 << 11):       # sign-magnitude, sign bit 11
            v = -(v & 0x7FF)
        return v

    def calib(self):
        return {n: {k: self.read(i, k) for k in ("min", "max", "homing", "torque")} for i, n in enumerate(NAMES, 1)}

    def positions(self):
        return {n: self.read(i, "pos") for i, n in enumerate(NAMES, 1)}

    def close(self):
        self.ph.closePort()


def readings(pos, cal):
    """Raw positions -> LeRobot normalised readings (as in test_dataset)."""
    out = []
    for n in NAMES:
        lo, hi = cal[n]["min"], cal[n]["max"]
        r = (pos[n] - lo) / (hi - lo)
        out.append(r * 100 if n == "gripper" else r * 200 - 100)
    return out
