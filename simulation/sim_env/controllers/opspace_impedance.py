import mujoco
import numpy as np
from dm_robotics.transformations import transformations as tr
from scipy.spatial.transform import Rotation as R, Slerp
from sim_env.utils.pseudo_inverse import custom_pinv
from sim_env.utils.quat_scalar_transformations import (scalar_first_to_scalar_last,
                                               scalar_last_to_scalar_first)

class  CartesianImpedanceController:
    def __init__(self, config, data, site_id):
        self.filter_params = 0.005
        self.nullspace_stiffness = 20.0
        self.joint1_nullspace_stiffness = 20.0
        self.delta_tau_max = 1.0
        self._set_parameters(config)

        self.q_d_nullspace = config.PANDA_HOME

        self.position_d = data.site_xpos[site_id].copy()
        self.orientation_d = tr.mat_to_quat(data.site_xmat[site_id].reshape((3, 3)))
        self.position_d_target = self.position_d.copy()
        self.orientation_d_target = self.orientation_d.copy()
        self.error_i = np.zeros(6)

        self.init_log()

    def reset(self, data, site_id):
        self.position_d = data.site_xpos[site_id].copy()
        self.orientation_d = tr.mat_to_quat(data.site_xmat[site_id].reshape((3, 3)))
        self.position_d_target = self.position_d.copy()
        self.orientation_d_target = self.orientation_d.copy()
        self.error_i = np.zeros(6)

        self.init_log()

    def init_log(self):
        self.ee_true_position = []
        self.target_position_10hz = []
        self.interpolated_target_position_1khz = []
        self.clipped_target_position_1khz = []

        self.ee_true_orientation = []
        self.target_orientation_10hz = []
        self.interpolated_target_orientation_1khz = []
        self.clipped_target_orientation_1khz = []

    def _set_parameters(self, config):
        self.clip = config.CLIP_ERR

        self.cartesian_stiffness = np.identity(6)
        self.cartesian_stiffness[:3, :3] = config.COMPLIANCE_PARAM["translational_stiffness"] * np.identity(3)
        self.cartesian_stiffness[3:, 3:] = config.COMPLIANCE_PARAM["rotational_stiffness"] * np.identity(3)

        self.cartesian_damping = np.identity(6)
        self.cartesian_damping[:3, :3] = config.COMPLIANCE_PARAM["translational_damping"] * np.identity(3)
        self.cartesian_damping[3:, 3:] = config.COMPLIANCE_PARAM["rotational_damping"] * np.identity(3)

        self.translational_clip_min = [-config.COMPLIANCE_PARAM["translational_clip_neg_x"],
                                       -config.COMPLIANCE_PARAM["translational_clip_neg_y"],
                                       -config.COMPLIANCE_PARAM["translational_clip_neg_z"]]
        self.translational_clip_max = [config.COMPLIANCE_PARAM["translational_clip_x"],
                                       config.COMPLIANCE_PARAM["translational_clip_y"],
                                       config.COMPLIANCE_PARAM["translational_clip_z"]]
        self.rotational_clip_min = [-config.COMPLIANCE_PARAM["rotational_clip_neg_x"],
                                    -config.COMPLIANCE_PARAM["rotational_clip_neg_y"],
                                    -config.COMPLIANCE_PARAM["rotational_clip_neg_z"]]
        self.rotational_clip_max = [config.COMPLIANCE_PARAM["rotational_clip_x"],
                                    config.COMPLIANCE_PARAM["rotational_clip_y"],
                                    config.COMPLIANCE_PARAM["rotational_clip_z"]]

        self.Ki = np.identity(6)
        self.Ki[:3, :3] = config.COMPLIANCE_PARAM["translational_Ki"] * np.identity(3)
        self.Ki[3:, 3:] = config.COMPLIANCE_PARAM["rotational_Ki"] * np.identity(3)

    def set_target(self, position_d_target, orientation_d_target):
        self.position_d_target = position_d_target.copy()
        sign = -1.0 if self.orientation_d_target.dot(orientation_d_target) < 0.0 else 1.0
        self.orientation_d_target = sign * orientation_d_target.copy()
        self.error_i = np.zeros(6)

    def update(self,
        model,
        data,
        site_id,
        dof_ids: np.ndarray,
        panda_ctrl_ids: np.ndarray,
        saturated: bool = True,
        log: bool = False,
    ) -> np.ndarray:
        if log:
            self.interpolated_target_position_1khz.append(self.position_d.copy())
            self.target_position_10hz.append(self.position_d_target.copy())

            self.interpolated_target_orientation_1khz.append(
                R.from_quat(scalar_first_to_scalar_last(self.orientation_d)).as_euler("xyz"))
            self.target_orientation_10hz.append(
                R.from_quat(scalar_first_to_scalar_last(self.orientation_d_target)).as_euler("xyz"))

        # get current state.
        q = data.qpos[dof_ids].copy()
        dq = data.qvel[dof_ids].copy()

        # error calculation
        error = np.zeros(6)

        # translational error
        x = data.site_xpos[site_id].copy()
        x_err = x - self.position_d
        if self.clip:
            for i in range(3):
                x_err[i] = np.clip(x_err[i], self.translational_clip_min[i],
                                             self.translational_clip_max[i])
            if log:
                self.clipped_target_position_1khz.append(x - x_err)
        error[:3] = x_err

        # rotational error #TODO
        quat = tr.mat_to_quat(data.site_xmat[site_id].reshape((3, 3)))
        if quat @ self.orientation_d < 0.0:
            quat *= -1.0

        quat_err = tr.quat_diff_active(source_quat=self.orientation_d, target_quat=quat)
        ori_err = quat_err[1:].copy()
        # if from HIL-SERL
        # quat_err = tr.quat_diff_passive(source_quat=quat, target_quat=self.orientation_d)
        # ori_err = - data.site_xmat[site_id].reshape((3, 3)) @ quat_err[1:].copy()

        if self.clip:
            for i in range(3):
                ori_err[i] = np.clip(ori_err[i], self.rotational_clip_min[i],
                                                 self.rotational_clip_max[i])
            if log:
                ori_err_quat_scalar_last = R.from_euler("xyz", ori_err).as_quat()
                ori_err_quat = scalar_last_to_scalar_first(ori_err_quat_scalar_last)
                clipped_quat = tr.quat_mul(tr.quat_conj(ori_err_quat), quat)
                self.clipped_target_orientation_1khz.append(
                    R.from_quat(scalar_first_to_scalar_last(clipped_quat)).as_euler("xyz"))
        error[3:] = ori_err

        self.error_i[:3] = np.clip(self.error_i[:3] + error[:3], -0.1, 0.1)
        self.error_i[3:] = np.clip(self.error_i[3:] + error[3:], -0.3, 0.3)

        # compute Jacobian of the eef site in world frame
        J_v = np.zeros((3, model.nv), dtype=np.float64)
        J_w = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(
            model,
            data,
            J_v,
            J_w,
            site_id,
        )
        J_v = J_v[:, dof_ids]
        J_w = J_w[:, dof_ids]
        J = np.concatenate([J_v, J_w], axis=0)

        # compute torque for control
        tau_task = J.T.dot(-self.cartesian_stiffness.dot(error)
                           -self.cartesian_damping.dot(J.dot(dq))
                           -self.Ki.dot(self.error_i))
        
        # stabilize the null space of Jacobian
        qe = self.q_d_nullspace - q
        qe[0] *= self.joint1_nullspace_stiffness
        dqe = dq.copy()
        dqe[0] *= 2 * np.sqrt(self.joint1_nullspace_stiffness)

        # jacobian_transpose_pinv = np.linalg.pinv(J.T)
        jacobian_transpose_pinv = custom_pinv(J.T) #TODO

        N = np.identity(7) - J.T.dot(jacobian_transpose_pinv) # nullspace projector
        tau_nullspace = N.dot(self.nullspace_stiffness * qe - 2 * np.sqrt(self.nullspace_stiffness) * dqe)

        # desired torque which includes gravity compensation
        tau_d = tau_task + tau_nullspace + data.qfrc_bias[dof_ids]

        if saturated:
            tau_J_d = data.qfrc_actuator[panda_ctrl_ids].copy()
            tau_d_saturated = np.zeros(7)
            assert tau_d.shape[0] == 7 and tau_J_d.shape[0] == 7
            for i in range(7):
                difference = tau_d[i] - tau_J_d[i]
                tau_d_saturated[i] = tau_J_d[i] + np.clip(difference, -self.delta_tau_max, self.delta_tau_max)
        else:
            tau_d_saturated = tau_d

        self.position_d = self.filter_params * self.position_d_target + (1.0 - self.filter_params) * self.position_d
        key_rots = R.from_quat([scalar_first_to_scalar_last(self.orientation_d),
                                scalar_first_to_scalar_last(self.orientation_d_target)])
        slerp = Slerp([0.0, 1.0], key_rots)
        orientation_d_scalar_last = slerp([self.filter_params])[0].as_quat()
        self.orientation_d = scalar_last_to_scalar_first(orientation_d_scalar_last)
        return tau_d_saturated
