"""Real hand joints: parsed from the GDK end state, never mixed into get_positions()."""

from types import SimpleNamespace

from shared.joint_names import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS
from web.runtime.ros_runtime import (
    GdkRosRuntime,
    MockRosRuntime,
    hand_positions_from_end_state,
)


def _block(names, start, key="position"):
    return {
        "names": list(names),
        "end_states": [{"id": i, key: start + 0.1 * i} for i in range(len(names))],
    }


def test_both_hands_are_read_by_joint_name():
    message = {
        "left_end_state": _block(LEFT_HAND_JOINTS, 0.0),
        "right_end_state": _block(RIGHT_HAND_JOINTS, 1.0),
    }

    hands = hand_positions_from_end_state(message)

    assert list(hands) == list(LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS)
    assert hands[LEFT_HAND_JOINTS[2]] == 0.2
    assert hands[RIGHT_HAND_JOINTS[0]] == 1.0


def test_object_messages_and_motor_position_are_understood():
    left = SimpleNamespace(
        names=list(LEFT_HAND_JOINTS),
        end_states=[SimpleNamespace(motor_position=0.5, position=9.0) for _ in LEFT_HAND_JOINTS],
    )
    message = SimpleNamespace(left_end_state=left, right_end_state=None)

    hands = hand_positions_from_end_state(message)

    # The motor position wins, as in the LeRobot runtime; the missing side is left out.
    assert hands == {name: 0.5 for name in LEFT_HAND_JOINTS}


def test_unknown_names_and_unreadable_values_are_left_out():
    message = {
        "left_end_state": {
            "names": ["gripper", LEFT_HAND_JOINTS[0], LEFT_HAND_JOINTS[1], LEFT_HAND_JOINTS[2]],
            "end_states": [{"position": 1.0}, {"position": "x"}, {}, {"position": 0.25}],
        },
    }

    assert hand_positions_from_end_state(message) == {LEFT_HAND_JOINTS[2]: 0.25}
    assert hand_positions_from_end_state(None) == {}
    assert hand_positions_from_end_state({}) == {}


def test_hand_joints_stay_out_of_the_positions_that_are_sent_back_as_targets():
    # stop_all_motion() sends get_positions() back as joint targets: no hand joints there.
    assert not set(MockRosRuntime().get_positions()) & set(LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS)
    assert MockRosRuntime().get_hand_positions() == {}
    assert callable(GdkRosRuntime.get_hand_positions)
