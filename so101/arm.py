from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

URDF = ET.parse(Path(__file__).with_name("so101.urdf")).getroot()
JOINTS = {j.get("name"): j for j in URDF.findall("joint")}
LINKS = {l.get("name"): l for l in URDF.findall("link")}
CHAIN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

def rigid(translation=(0,0,0), rotation=None):
    matrix = np.eye(4)
    matrix[:3,3] = translation
    if rotation is not None:
        matrix[:3,:3] = rotation
    return matrix

def origin(tag):
    if tag is None:
        return np.eye(4)
    rpy = [float(v) for v in tag.get("rpy", "0 0 0").split()]
    xyz = [float(v) for v in tag.get("xyz", "0 0 0").split()]
    return rigid(xyz, Rotation.from_euler("xyz", rpy).as_matrix())

def point(matrix, xyz):
    return np.asarray(xyz) @ matrix[:3,:3].T + matrix[:3,3]

@lru_cache
def stl(filename):
    dtype = np.dtype([("normal", "<f4", 3), ("triangle", "<f4", (3,3)), ("attribute", "<u2")])
    data = np.fromfile(Path(__file__).parent / filename, offset=84, dtype=dtype)
    points, indices = np.unique(data["triangle"].reshape(-1,3), axis=0, return_inverse=True)
    return points, indices.reshape(-1,3)

def transforms(angles, base):
    links = {"base_link":base}
    for name, angle in zip(CHAIN, angles, strict=True):
        joint = JOINTS[name]
        parent = links[joint.find("parent").get("link")]
        links[joint.find("child").get("link")] = (
            parent @ origin(joint.find("origin"))
            @ rigid(rotation=Rotation.from_euler("z", angle).as_matrix())
        )
    return links

def visuals(links):
    for link, pose in links.items():
        for visual in LINKS[link].findall("visual"):
            filename = visual.find("geometry/mesh").get("filename")
            color = visual.find("material").get("name")
            yield link, filename, color, pose @ origin(visual.find("origin"))

if __name__=="__main__":
    base = rigid((.25,.253,.0024),Rotation.from_euler("z",180,degrees=True).as_matrix())
    import sys
    for angles in ([0,0,0,0,0,30], [0,95,95,0,0,30], [0,95,-95,0,0,30],
                   [0,-95,95,0,0,30], [0,-95,-95,0,0,30]) if len(sys.argv)==1 else [[float(a) for a in sys.argv[1:]]]:
        links = transforms(np.deg2rad(angles),base)
        print(angles)
        for k,m in links.items():
            print(k, np.round(m[:3,3],3))
        for l,f,c,m in visuals(links):
            if l in ("gripper_link","moving_jaw_so101_v1_link", "base_link"):
                pts=point(m,stl(f)[0]); low=pts[pts[:,2].argmin()]
                print(Path(f).stem, np.round(pts.min(0),3),np.round(pts.max(0),3), "low",np.round(low,3))
