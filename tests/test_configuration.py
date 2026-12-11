"""Keep physical addresses, joint identity and operator documentation aligned."""

from pathlib import Path
import re

from mozi.constants import MOTOR_SIGN, MOTOR_TO_ID


ROOT = Path(__file__).resolve().parents[1]


def test_grouped_servo_ids_preserve_joint_order():
    """Independent joint names prevent a consistent but incorrect cross-end remap."""
    expected_joints = (
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
        "left_ankle_pitch", "left_ankle_roll",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
        "right_ankle_pitch", "right_ankle_roll",
        "left_shoulder_pitch", "left_shoulder_roll", "left_elbow",
        "right_shoulder_pitch", "right_shoulder_roll", "right_elbow", "head",
    )
    expected_ids = (
        12, 11, 10, 13, 14, 15,
        22, 21, 20, 23, 24, 25,
        30, 31, 32,
        40, 41, 42,
        50,
    )
    assert list(MOTOR_TO_ID.items()) == list(zip(expected_joints, expected_ids))
    assert len(set(MOTOR_TO_ID.values())) == len(MOTOR_TO_ID)


def test_documented_joint_mapping_matches_runtime():
    """Check every documented index, physical ID, joint name and direction sign."""
    expected = [(index, servo_id, name, MOTOR_SIGN[name])
                for index, (name, servo_id) in enumerate(MOTOR_TO_ID.items())]
    for lang, deployment_name, architecture_name in (("zh", "部署.md", "架构.md"), ("en", "deployment.md", "architecture.md")):
        deployment = (ROOT / "docs" / lang / deployment_name).read_text(encoding="utf-8")
        rows = re.findall(
            r"^\| (\d+) \| (\d+) \| `([^`]+)` \| [^|]+ \| ([+-]1) \|$",
            deployment, re.MULTILINE,
        )
        actual = [(int(index), int(servo_id), name, int(sign))
                  for index, servo_id, name, sign in rows]
        assert actual == expected
        architecture = (ROOT / "docs" / lang / architecture_name).read_text(encoding="utf-8")
        assert f"`{','.join(str(servo_id) for servo_id in MOTOR_TO_ID.values())}`" in architecture
