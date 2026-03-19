import os
import random
import numpy as np
from argparse import ArgumentParser

import torch
from PIL import Image
import imageio

from td3 import TD3, ReplayBuffer
from env import Env, ContactError
from camera import Camera
from robots.panda_robot import Robot
from utils import radian2degree, degree2radian
from sapien.core import Pose, ArticulationJointType


def build_td3(ckpt_dir, epoch, device):
    # 这些超参和 RL_train_push_door_mp.py 中保持一致（简化版）
    hidden_dim = 512
    policy_target_update_interval = 3

    pos_range = 0.4
    rot_range = np.pi * 30.0 / 180.0
    action_range = torch.tensor(
        [pos_range, pos_range, pos_range, rot_range, rot_range, rot_range],
        device=device,
        dtype=torch.float32,
    )
    action_dim = 6

    # state_dim 必须与训练 TD3 时完全一致。
    # 查看 RL_train_push_door_mp.py 中的计算公式，并结合 checkpoint 中
    # QNetwork 第一层 in_features=state_dim+action_dim=41，可得 state_dim=35。
    state_dim = 35
    num_steps = 4

    replay_buffer = ReplayBuffer(1)
    td3 = TD3(
        replay_buffer,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        policy_target_update_interval=policy_target_update_interval,
        action_range=action_range,
        q_lr=1e-4,
        policy_lr=1e-4,
        device=device,
        pred_world_xyz=0,
        wp_rot=True,
    ).to(device)
    td3.load_model(path=os.path.join(ckpt_dir, f"td3_{epoch}"))
    td3.eval()
    return td3, num_steps


def run_one_episode(env, cam, td3, shape_id, cat, gif_path, device, task_lower=10.0, task_upper=30.0, task_succ_margin=0.10):
    """
    参考 RL_train_push_door_mp.py 中的 run_an_RL，做一个简化版 evaluation：
    - 固定 category/shape_id
    - 采样一个接触点和法向
    - 按 TD3 policy 执行若干个 waypoint
    - 用和训练时类似的角度阈值判断成功与否
    - 保存 gif 到 gif_path
    """
    primact_type = "pushing"

    # 1) 创建对象
    object_urdf_fn = f"../data/where2act_original_sapien_dataset/{shape_id}/mobility_vhacd.urdf"
    target_part_state = "random-middle"
    object_material = env.get_material(4, 4, 0.01)
    joint_angles = env.load_object(object_urdf_fn, object_material, state=target_part_state, target_part_id=-1)
    env.render()

    # 2) 相机 & movable mask（与训练时 no_gui 路径一致：仅使用 Camera 自身）
    cam.change_pose(random_position=True, restrict_dir=True)
    env.render()
    rgb, depth = cam.get_observation()
    cam_XYZA_id1, cam_XYZA_id2, cam_XYZA_pts = cam.compute_camera_XYZA(depth)
    cam_XYZA = cam.compute_XYZA_matrix(cam_XYZA_id1, cam_XYZA_id2, cam_XYZA_pts, depth.shape[0], depth.shape[1])

    object_link_ids = env.movable_link_ids
    gt_movable_link_mask = cam.get_movable_link_mask(object_link_ids)
    xs, ys = np.where(gt_movable_link_mask > 0)
    if len(xs) == 0:
        # 无可动像素，直接失败
        env.scene.remove_articulation(env.object)
        return False, 0.0

    idx = np.random.randint(len(xs))
    x, y = xs[idx], ys[idx]
    target_part_id = object_link_ids[gt_movable_link_mask[x, y] - 1]
    env.set_target_object_part_actor_id(target_part_id)

    # 3) 关节信息 & 任务角度
    joint_type = env.target_object_part_joint_type
    if joint_type != ArticulationJointType.REVOLUTE:
        env.scene.remove_articulation(env.object)
        return False, 0.0
    joint_angles = env.joint_angles
    target_part_joint_idx = env.target_object_part_joint_id
    joint_angle_lower = env.joint_angles_lower[target_part_joint_idx]
    joint_angle_upper = env.joint_angles_upper[target_part_joint_idx]
    joint_angle_lower_degree = radian2degree(joint_angle_lower)
    joint_angle_upper_degree = radian2degree(joint_angle_upper - joint_angle_lower)
    task_upper_clamped = min(joint_angle_upper_degree, task_upper)
    task_lower_clamped = task_lower
    task_degree = random.random() * (task_upper_clamped - task_lower_clamped) + task_lower_clamped
    task = degree2radian(task_degree)

    joint_angles = env.update_joint_angle(joint_angles, target_part_joint_idx, target_part_state, task_degree, push=True, pull=False)
    env.set_object_joint_angles(joint_angles)
    env.render()

    # 4) 接触点 & 方向
    gt_nor = cam.get_normal_map()
    joint_origins = env.get_target_part_origins_new(target_part_id=target_part_id)
    joint_axes = env.get_target_part_axes_new(target_part_id=target_part_id)
    axes_dir = env.get_target_part_axes_dir_new(target_part_id)

    direction_cam = gt_nor[x, y, :3]
    direction_cam /= np.linalg.norm(direction_cam)
    direction_world = cam.get_metadata()["mat44"][:3, :3] @ direction_cam

    position_cam = cam_XYZA[x, y, :3]
    position_cam_xyz1 = np.ones((4,), dtype=np.float32)
    position_cam_xyz1[:3] = position_cam
    position_world_xyz1 = cam.get_metadata()["mat44"] @ position_cam_xyz1
    position_world = position_world_xyz1[:3]

    state_joint_origins = joint_origins
    state_joint_origins[-1] = position_world[-1]
    state_ctpt_dis_to_joint = np.linalg.norm(state_joint_origins - position_world)

    # 5) 初始末端位姿（和 RL_train_push_door_mp.py 中一致的构造）
    up = np.array(direction_world, dtype=np.float32)
    forward = np.random.randn(3).astype(np.float32)
    forward /= np.linalg.norm(forward)
    while abs(up @ forward) > 0.99:
        forward = np.random.randn(3).astype(np.float32)
        forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    forward = np.cross(left, up)
    forward /= np.linalg.norm(forward)

    rotmat = np.eye(4, dtype=np.float32)
    rotmat[:3, 0] = forward
    rotmat[:3, 1] = left
    rotmat[:3, 2] = up

    start_rotmat = rotmat.copy()
    start_rotmat[:3, 3] = position_world - direction_world * 0.15
    start_pose = Pose().from_transformation_matrix(start_rotmat)
    start_gripper_root_position = position_world - direction_world * 0.15

    end_rotmat = start_rotmat.copy()
    end_rotmat[:3, 3] = position_world - direction_world * 0.1

    robot_urdf_fn = "./robots/panda_gripper.urdf"
    robot_material = env.get_material(4, 4, 0.01)
    robot = Robot(env, robot_urdf_fn, robot_material, open_gripper=("pulling" in primact_type))
    env.end_checking_contact(robot.hand_actor_id, robot.gripper_actor_ids, False)

    # 6) 预推
    robot.robot.set_root_pose(start_pose)
    robot.close_gripper()
    env.render()
    env.start_checking_contact(robot.hand_actor_id, robot.gripper_actor_ids, False)

    start_target_part_qpos = env.get_target_part_qpos()
    try:
        robot.move_to_target_pose(end_rotmat, 400)
    except Exception:
        env.scene.remove_articulation(env.object)
        env.scene.remove_articulation(robot.robot)
        return False, 0.0
    robot.wait_n_steps(120)
    end_target_part_qpos = env.get_target_part_qpos()
    radian_dis = radian2degree(end_target_part_qpos - start_target_part_qpos)
    if radian_dis > -2:
        # 预推方向不对，直接跳过
        env.scene.remove_articulation(env.object)
        env.scene.remove_articulation(robot.robot)
        return False, 0.0
    env.scene.remove_articulation(robot.robot)

    env.set_object_joint_angles(joint_angles)
    env.render()

    # 7) 重新加载抓手，开始主交互
    robot = Robot(env, robot_urdf_fn, robot_material, open_gripper=("pulling" in primact_type))
    env.end_checking_contact(robot.hand_actor_id, robot.gripper_actor_ids, False)
    robot.robot.set_root_pose(start_pose)
    env.render()
    env.start_checking_contact(robot.hand_actor_id, robot.gripper_actor_ids, False)

    init_target_part_qpos = env.get_target_part_qpos()
    target_link_mat44 = env.get_target_part_pose().to_transformation_matrix()
    position_local_xyz1 = np.linalg.inv(target_link_mat44) @ position_world_xyz1

    num_steps = 4
    step_one_hot = np.eye(num_steps + 1)
    waypoints = []

    state_RL = []
    ep_r = 0.0
    success = True

    # 初始 state（严格对齐 RL_train_push_door_mp.py 中的构造和开关配置）:
    # 对应开关：state_initial_position, state_joint_origins, state_initial_dir, state_axes_all = True
    # 其余 (with_step, state_ctpt_dis_to_joint, state_axes, state_initial_up_dir) = False
    state_RL.append(env.get_target_part_qpos())
    state_RL.append((init_target_part_qpos - task) - env.get_target_part_qpos())
    state_RL.append(-1 * task)
    # state_initial_position
    state_RL.extend(start_gripper_root_position.tolist())
    # contact point
    state_RL.extend(position_world.tolist())
    # gripper finger 初始位置
    initial_gripper_finger_position = position_world - 0.02 * direction_world
    state_RL.extend(initial_gripper_finger_position.tolist())
    # 机械臂 qpos（8 维）
    state_RL.extend(robot.robot.get_qpos().tolist())
    # state_axes_all: 所有关节轴（3 维）
    state_RL.extend(joint_axes)
    # state_initial_dir: up, forward, left（9 维）
    state_RL.extend(up.tolist())
    state_RL.extend(forward.tolist())
    state_RL.extend(left.tolist())
    # state_joint_origins（3 维）
    state_RL.extend(state_joint_origins.tolist())
    cur_state = torch.FloatTensor(state_RL).view(1, -1).to(device)

    # gif 帧缓存
    imgs = []
    rgb_pose, _ = cam.get_observation()
    imgs.append(Image.fromarray((rgb_pose * 255).astype(np.uint8)))

    min_distance_degree = 1e9
    for step_idx in range(num_steps):
        with torch.no_grad():
            next_qpos = td3.policy_net.get_action(cur_state, deterministic=True, explore_noise_scale=0.0)
        waypoint = next_qpos.detach().cpu().numpy()

        final_rotmat = start_rotmat.copy()
        final_rotmat[0, 3] += waypoint[0]
        final_rotmat[1, 3] += waypoint[1]
        final_rotmat[2, 3] += waypoint[2]
        try:
            robot.move_to_target_pose(final_rotmat, 500, cam=cam, vis_gif=False)
            robot.wait_n_steps(150, vis_gif=False)
        except Exception:
            success = False
            break

        waypoints.append(robot.robot.get_qpos().tolist())
        target_part_trans = env.get_target_part_pose().to_transformation_matrix()
        now_contact_point_position = target_part_trans @ position_local_xyz1
        now_contact_point_position = now_contact_point_position[:3]

        now_qpos = robot.robot.get_qpos().tolist()
        now_gripper_root_position = position_world - 0.15 * direction_world + now_qpos[0] * forward + now_qpos[1] * left + now_qpos[2] * up

        # 更新 door 状态
        distance = np.abs((init_target_part_qpos - task) - env.get_target_part_qpos())
        final_distance = radian2degree(distance)
        if final_distance < min_distance_degree:
            min_distance_degree = final_distance

        # 记录 gif
        rgb_pose, _ = cam.get_observation()
        imgs.append(Image.fromarray((rgb_pose * 255).astype(np.uint8)))

        # 简单的成功判定
        if distance < degree2radian(abs(task_degree) * task_succ_margin):
            break

    # 写 gif
    if gif_path is not None and len(imgs) > 0:
        os.makedirs(os.path.dirname(gif_path), exist_ok=True)
        imageio.mimsave(gif_path, imgs, duration=0.06)

    # 最终是否成功
    if distance < degree2radian(abs(task_degree) * task_succ_margin):
        success = True
    else:
        success = False

    env.scene.remove_articulation(env.object)
    env.scene.remove_articulation(robot.robot)

    return success, ep_r


def load_val_shapes(val_list_path, cats=None):
    shapes = []
    with open(val_list_path, "r") as f:
        for line in f:
            sid, cat = line.strip().split()
            if (cats is None) or (cat in cats):
                shapes.append((sid, cat))
    return shapes


def main():
    parser = ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True, help="directory containing td3_XXXX checkpoints")
    parser.add_argument("--epoch", type=int, required=True, help="epoch number of td3_XXXX to load")
    parser.add_argument("--out_dir", type=str, required=True, help="output directory for gifs and logs")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--val_list", type=str, default="../stats/train_VAT_test_data_list.txt")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    td3, num_steps = build_td3(args.ckpt_dir, args.epoch, device=device)

    # 验证集 shape（只选 Door）
    val_shapes = load_val_shapes(args.val_list, cats=["Door"])
    if len(val_shapes) == 0:
        print("No Door shapes found in val_list.")
        return

    os.makedirs(os.path.join(args.out_dir, "result_succ_imgs"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "result_fail_imgs"), exist_ok=True)

    env = Env(show_gui=False)
    cam = Camera(env, random_position=True, restrict_dir=True)

    succ_cnt = 0
    for epi in range(args.num_episodes):
        shape_id, cat = random.choice(val_shapes)
        print(f"[Episode {epi}] shape={shape_id}, cat={cat}")
        gif_base = f"episode_{epi}_{cat}_{shape_id}.gif"
        gif_path = os.path.join(args.out_dir, "result_fail_imgs", gif_base)

        try:
            success, ep_r = run_one_episode(
                env,
                cam,
                td3,
                shape_id=shape_id,
                cat=cat,
                gif_path=gif_path,
                device=device,
            )
        except ContactError:
            success = False
            ep_r = 0.0

        if success:
            succ_cnt += 1
            gif_dir = "result_succ_imgs"
        else:
            gif_dir = "result_fail_imgs"
        final_gif_path = os.path.join(args.out_dir, gif_dir, gif_base)
        print(f"  success={success}, ep_r={ep_r:.3f}, gif={final_gif_path}")

    print(f"Success rate: {succ_cnt}/{args.num_episodes} = {succ_cnt/args.num_episodes:.3f}")


if __name__ == "__main__":
    main()

