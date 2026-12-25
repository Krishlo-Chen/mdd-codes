"""Conversion from the HumanML3D pose representation to joint positions."""
import torch


def rotate_y(points, angle):
    """Rotate (..., 3) points about the vertical axis. angle broadcasts to points[..., 0]."""
    x, y, z = points.unbind(-1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.stack([cos * x - sin * z, y, sin * x + cos * z], dim=-1)


def pose_to_joints(pose, num_joints):
    """(..., frames, dim_pose) features, not normalized, to (..., frames, joints, 3) positions."""
    # The root stores its rotation and velocity relative to the previous frame.
    previous = torch.cat([torch.zeros_like(pose[..., :1, :4]), pose[..., :-1, :4]], dim=-2)
    angle = 2 * torch.cumsum(previous[..., 0], dim=-1)
    velocity = torch.stack([previous[..., 1], torch.zeros_like(angle), previous[..., 2]], dim=-1)
    root = torch.cumsum(rotate_y(velocity, angle), dim=-2)

    joints = pose[..., 4:4 + (num_joints - 1) * 3].reshape(*pose.shape[:-1], num_joints - 1, 3)
    joints = rotate_y(joints, angle[..., None]) + root[..., None, :]
    root = torch.stack([root[..., 0], pose[..., 3], root[..., 2]], dim=-1)
    return torch.cat([root[..., None, :], joints], dim=-2)
