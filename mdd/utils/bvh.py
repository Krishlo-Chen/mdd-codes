"""Converts the 22 joint positions of HumanML3D to a BVH file, with inverse kinematics."""
import numpy as np
from scipy.spatial.transform import Rotation

# Joints in BVH order: name, parent, index in HumanML3D, offset from the parent in meters.
SKELETON = (
    ('Hips', -1, 0, (-0.001795, -0.223333, 0.028219)),
    ('LeftUpLeg', 0, 1, (0.069520, -0.091406, -0.006815)),
    ('LeftLeg', 1, 4, (0.034277, -0.375199, -0.004496)),
    ('LeftFoot', 2, 7, (-0.013596, -0.397961, -0.043693)),
    ('LeftToe', 3, 10, (0.026358, -0.055791, 0.119288)),
    ('RightUpLeg', 0, 2, (-0.067670, -0.090522, -0.004320)),
    ('RightLeg', 5, 5, (-0.038290, -0.382569, -0.008850)),
    ('RightFoot', 6, 8, (0.015774, -0.398415, -0.042312)),
    ('RightToe', 7, 11, (-0.025372, -0.048144, 0.123348)),
    ('Spine', 0, 3, (-0.002533, 0.108963, -0.026696)),
    ('Spine1', 9, 6, (0.005487, 0.135180, 0.001092)),
    ('Spine2', 10, 9, (0.001457, 0.052922, 0.025425)),
    ('Neck', 11, 12, (-0.002778, 0.213870, -0.042857)),
    ('Head', 12, 15, (0.005152, 0.064970, 0.051349)),
    ('LeftShoulder', 11, 13, (0.078845, 0.121749, -0.034090)),
    ('LeftArm', 14, 16, (0.090977, 0.030469, -0.008868)),
    ('LeftForeArm', 15, 18, (0.259612, -0.012772, -0.027456)),
    ('LeftHand', 16, 20, (0.249234, 0.008986, -0.001171)),
    ('RightShoulder', 11, 14, (-0.081759, 0.118833, -0.038615)),
    ('RightArm', 18, 17, (-0.096012, 0.032551, -0.009143)),
    ('RightForeArm', 19, 19, (-0.253742, -0.013329, -0.021401)),
    ('RightHand', 20, 21, (-0.255298, 0.007772, -0.005559)),
)
NAMES, PARENTS, ORDER, OFFSETS = zip(*SKELETON)
OFFSETS = np.array(OFFSETS)
CHILDREN = [[c for c, parent in enumerate(PARENTS) if parent == j] for j in range(len(PARENTS))]

# Foot joint in HumanML3D, largest squared step per frame and largest height that count as contact.
FOOT_CONTACTS = ((7, 0.05, 0.06), (10, 0.2, 0.03), (8, 0.05, 0.06), (11, 0.2, 0.03))
BLEND_FRAMES = 5


def fix_foot_contact(joints):
    """Put the motion on the floor and hold each foot still while it touches the ground."""
    joints = joints.copy()
    contacts = []
    for foot, max_step, max_height in FOOT_CONTACTS:
        step = ((joints[1:, foot] - joints[:-1, foot]) ** 2)
        contact = (step.sum(-1) < max_step) & (joints[:-1, foot, 1] < max_height)
        contacts.append(np.append(contact, contact[-1:]))

    heights = np.sort(joints[:, [foot for foot, _, _ in FOOT_CONTACTS], 1].min(axis=1))
    floor = heights[len(heights) // 4:len(heights) // 2].mean()
    if floor <= 0.5:  # otherwise the person does not stand, for example when swimming
        joints[..., 1] -= floor

    def smooth(t):
        return 2 * t ** 3 - 3 * t ** 2 + 1

    for (foot, _, _), contact in zip(FOOT_CONTACTS, contacts):
        track = joints[:, foot]
        frames = np.flatnonzero(contact)
        # Every run of contact frames gets one position on the floor.
        for run in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1):
            if len(run):
                track[run] = track[run].mean(axis=0) * (1, 0, 1)

        # Frames near a contact move smoothly towards it.
        for s in np.flatnonzero(~contact):
            def towards(c):
                weight = smooth((abs(s - c) + 1) / (BLEND_FRAMES + 1))
                return track[s] + weight * (track[c] - track[s])

            before = frames[(frames < s) & (frames >= s - BLEND_FRAMES)]
            after = frames[(frames > s) & (frames <= s + BLEND_FRAMES)]
            if len(before) and len(after):
                left, right = before[-1], after[0]
                weight = smooth((s - left + 1) / (right - left + 1))
                track[s] = towards(right) + weight * (towards(left) - towards(right))
            elif len(before) or len(after):
                track[s] = towards(before[-1] if len(before) else after[0])
    return joints


def solve_rotations(targets, iterations):
    """Turn every joint until its bones point along the target bones.

    targets: (frames, joints, 3) in BVH order. Returns local rotation matrices and joint positions.
    """
    frames, num_joints = targets.shape[:2]
    local = np.tile(np.eye(3), (frames, num_joints, 1, 1))
    world = np.empty_like(local)
    positions = np.empty_like(targets)
    for i in range(iterations + 1):
        for j, parent in enumerate(PARENTS):
            if parent < 0:
                world[:, j], positions[:, j] = local[:, j], targets[:, j]
            else:
                world[:, j] = world[:, parent] @ local[:, j]
                positions[:, j] = positions[:, parent] + world[:, parent] @ OFFSETS[j]
            if i == iterations or not CHILDREN[j]:
                continue

            # Rotation from each current bone to its target, in the frame of the joint.
            turns = []
            for child in CHILDREN[j]:
                bone = OFFSETS[child] / np.linalg.norm(OFFSETS[child])
                target = np.einsum('fji,fj->fi', world[:, j], targets[:, child] - positions[:, j])
                target /= np.linalg.norm(target, axis=-1, keepdims=True) + 1e-10
                axis = np.cross(bone[None], target)
                axis /= np.linalg.norm(axis, axis=-1, keepdims=True) + 1e-10
                turns.append(axis * np.arccos((target @ bone).clip(-1, 1))[:, None])
            turn = Rotation.from_rotvec(np.mean(turns, axis=0)).as_matrix()
            local[:, j] = local[:, j] @ turn
            world[:, j] = world[:, j] @ turn
    return local, positions


def write_bvh(path, rotations, root, fps):
    lines = ['HIERARCHY']

    def write_joint(j, indent):
        tab = '\t' * indent
        channels = '6 Xposition Yposition Zposition' if j == 0 else '3'
        lines.extend([f'{tab}{"ROOT" if j == 0 else "JOINT"} {NAMES[j]}', tab + '{',
                      f'{tab}\tOFFSET ' + ' '.join(f'{v:.6f}' for v in OFFSETS[j]),
                      f'{tab}\tCHANNELS {channels} Zrotation Yrotation Xrotation'])
        for child in CHILDREN[j]:
            write_joint(child, indent + 1)
        if not CHILDREN[j]:
            lines.extend([f'{tab}\tEnd Site', f'{tab}\t{{', f'{tab}\t\tOFFSET 0 0 0', f'{tab}\t}}'])
        lines.append(tab + '}')

    write_joint(0, 0)
    lines.extend(['MOTION', f'Frames: {len(root)}', f'Frame Time: {1 / fps:.6f}'])
    angles = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_euler('ZYX', degrees=True)
    for frame in np.concatenate([root, angles.reshape(len(root), -1)], axis=1):
        lines.append(' '.join(f'{v:.6f}' for v in frame))
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def save_bvh(path, joints, fps=20, foot_contact=True, iterations=100):
    """joints: (frames, 22, 3). Returns the joint positions of the fitted skeleton."""
    joints = np.asarray(joints, dtype=float)
    if foot_contact:
        joints = fix_foot_contact(joints)
    rotations, positions = solve_rotations(joints[:, ORDER], iterations)
    write_bvh(path, rotations, positions[:, 0], fps)
    fitted = np.empty_like(positions)
    fitted[:, ORDER] = positions
    return fitted
