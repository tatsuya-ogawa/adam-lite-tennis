from __future__ import annotations

from math import prod

import torch

from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms
from rsl_rl.runners.on_policy_runner import OnPolicyRunner


def _phase_bounds() -> tuple[float, float]:
    """The swing_phase clip, read from the policy side so the two halves agree (imported here:
    at module level it closes a circle through mjlab.rl)."""
    from mjlab.tasks.rally import amp_obs as rally_amp

    return rally_amp.PHASE_LO, rally_amp.PHASE_HI


class AmpOnPolicyRunner(OnPolicyRunner):
    """AMP runner: expert samples are ``num_frames`` consecutive AMP observations (concat)."""

    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        # Accept extra runner kwargs (e.g. registry_name) for compatibility with mjlab train launcher.
        super().__init__(env=env, train_cfg=train_cfg, log_dir=log_dir, device=device)
        self._amp_term_names, self._amp_term_dims = self._resolve_amp_term_spec()
        self._amp_num_frames = max(1, int(getattr(self.alg, "amp_num_frames", 1)))
        if hasattr(self.alg, "set_amp_expert_sampler"):
            self.alg.set_amp_expert_sampler(self._sample_expert_amp_sequences)
        # The second discriminator (legs and pelvis), when the task has its group.
        obs_mgr = getattr(self.env.unwrapped, "observation_manager", None)
        if obs_mgr is not None and "amp_legs_obs" in obs_mgr.active_terms and getattr(self.alg, "legs", None) is not None:
            names = tuple(obs_mgr.active_terms["amp_legs_obs"])
            dims = {n: int(prod(d)) for n, d in zip(names, obs_mgr.group_obs_term_dim["amp_legs_obs"], strict=False)}
            self._legs_spec = (names, dims)
            self.alg.set_amp_legs_expert_sampler(self._sample_expert_legs_sequences)
        # The third (ready: the upper body between strokes, amp_ppo.py), when the task has its group.
        if obs_mgr is not None and "amp_ready_obs" in obs_mgr.active_terms and getattr(self.alg, "ready", None) is not None:
            names = tuple(obs_mgr.active_terms["amp_ready_obs"])
            dims = {n: int(prod(d)) for n, d in zip(names, obs_mgr.group_obs_term_dim["amp_ready_obs"], strict=False)}
            self._ready_spec = (names, dims)
            self.alg.ready.sampler = self._sample_expert_ready_sequences

    def _sample_expert_amp_sequences(self, batch_size: int) -> torch.Tensor | None:
        """Sample expert AMP sequences: concat of ``amp_num_frames`` consecutive motion frames."""
        env = self.env.unwrapped
        motion_cmd = env.command_manager.get_term("motion")
        motion = motion_cmd.motion
        lengths = motion.lengths
        if lengths.numel() == 0:
            return None

        device = lengths.device
        bs = int(batch_size)
        # By duration, not by clip. The clips run from 98 to 2995 frames, and
        # drawing the clip uniformly first makes a frame of the shortest one
        # thirty times more likely than a frame of the longest - so the set the
        # discriminator calls "real" is weighted toward whatever happens to be
        # in the short clips rather than toward what a player actually spends
        # time doing.
        w = torch.clamp(lengths - (self._amp_num_frames - 1), min=0).to(torch.float32)
        if float(w.sum()) <= 0.0:
            motion_ids = torch.randint(0, motion.num_motions, (bs,), device=device)
        else:
            motion_ids = torch.multinomial(w, bs, replacement=True)
        clip_lens = lengths[motion_ids]
        # Consecutive frames t, t+1, ..., t + num_frames - 1 (same layout as policy-side buffer concat).
        max_t = torch.clamp(clip_lens - self._amp_num_frames, min=0)
        t = torch.floor(torch.rand(bs, device=device) * (max_t.to(torch.float32) + 1.0)).to(torch.long)
        offsets = torch.arange(self._amp_num_frames, device=device).unsqueeze(0)
        all_steps = t.unsqueeze(1) + offsets
        all_steps = torch.minimum(all_steps, (clip_lens - 1).unsqueeze(1))

        frames: list[torch.Tensor] = []
        for i in range(self._amp_num_frames):
            frames.append(self._build_amp_obs_from_motion(motion_cmd, motion_ids, all_steps[:, i]))
        seq = torch.cat(frames, dim=-1)
        expected_dim = int(getattr(self.alg.discriminator, "input_dim", seq.shape[-1]))
        if seq.shape[-1] != expected_dim:
            raise ValueError(
                "AMP expert sequence dim mismatch: "
                f"got={seq.shape[-1]}, expected={expected_dim}, "
                f"amp_terms={self._amp_term_names}, amp_num_frames={self._amp_num_frames}"
            )
        return seq.to(self.device)

    def _sample_expert_legs_sequences(self, batch_size: int) -> torch.Tensor | None:
        """As _sample_expert_amp_sequences, from the legs' motion command and features."""
        motion_cmd = self.env.unwrapped.command_manager.get_term("motion_legs")
        motion = motion_cmd.motion
        lengths = motion.lengths
        if lengths.numel() == 0:
            return None
        device, bs, nf = lengths.device, int(batch_size), self._amp_num_frames
        w = torch.clamp(lengths - (nf - 1), min=0).to(torch.float32)
        motion_ids = (torch.multinomial(w, bs, replacement=True) if float(w.sum()) > 0.0
                      else torch.randint(0, motion.num_motions, (bs,), device=device))
        clip_lens = lengths[motion_ids]
        max_t = torch.clamp(clip_lens - nf, min=0)
        t = torch.floor(torch.rand(bs, device=device) * (max_t.to(torch.float32) + 1.0)).to(torch.long)
        steps = torch.minimum(t.unsqueeze(1) + torch.arange(nf, device=device).unsqueeze(0), (clip_lens - 1).unsqueeze(1))
        seq = torch.cat([self._build_legs_obs_from_motion(motion_cmd, motion_ids, steps[:, i]) for i in range(nf)], dim=-1)
        return seq.to(self.device)

    def _sample_expert_ready_sequences(self, batch_size: int) -> torch.Tensor | None:
        """As _sample_expert_legs_sequences, from the ready position clips (motion_ready)."""
        motion_cmd = self.env.unwrapped.command_manager.get_term("motion_ready")
        motion = motion_cmd.motion
        lengths = motion.lengths
        if lengths.numel() == 0:
            return None
        device, bs, nf = lengths.device, int(batch_size), self._amp_num_frames
        w = torch.clamp(lengths - (nf - 1), min=0).to(torch.float32)
        motion_ids = (torch.multinomial(w, bs, replacement=True) if float(w.sum()) > 0.0
                      else torch.randint(0, motion.num_motions, (bs,), device=device))
        clip_lens = lengths[motion_ids]
        max_t = torch.clamp(clip_lens - nf, min=0)
        t = torch.floor(torch.rand(bs, device=device) * (max_t.to(torch.float32) + 1.0)).to(torch.long)
        steps = torch.minimum(t.unsqueeze(1) + torch.arange(nf, device=device).unsqueeze(0), (clip_lens - 1).unsqueeze(1))
        seq = torch.cat([self._build_ready_obs_from_motion(motion_cmd, motion_ids, steps[:, i]) for i in range(nf)], dim=-1)
        return seq.to(self.device)

    def _build_ready_obs_from_motion(self, motion_cmd, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        """The reference side of amp_ready_obs: the upper body's poses in the torso's frame and its joints, as
        amp_obs.body_pos_b / body_ori_b / joint_pos / joint_vel compute them on the robot. The masks are a
        forehand's (the policy side's stroke flag while the forehand learner waits after its own ball)."""
        from mjlab.tasks.rally import amp_obs as rally_amp

        names, dims = self._ready_spec
        m = motion_cmd.motion
        pos = m.gather_body_pos_w(motion_ids, time_steps)
        quat = m.gather_body_quat_w(motion_ids, time_steps)
        b, nb = pos.shape[0], pos.shape[1]
        a = int(motion_cmd.motion_anchor_body_index)
        pos_b, quat_b = subtract_frame_transforms(pos[:, a].unsqueeze(1).repeat(1, nb, 1), quat[:, a].unsqueeze(1).repeat(1, nb, 1),
                                                  pos, quat)
        jp = m.gather_joint_pos(motion_ids, time_steps)
        jv = m.gather_joint_vel(motion_ids, time_steps)
        sub = motion_cmd.amp_joint_subset
        robot_ids = motion_cmd._motion_to_robot_joint_ids
        if sub is not None:
            jp, jv, robot_ids = jp[:, sub], jv[:, sub], robot_ids[sub]
        lim = motion_cmd.robot.data.joint_pos_limits[0, robot_ids].to(jp.device)
        jp = torch.maximum(torch.minimum(jp, lim[:, 1]), lim[:, 0])
        default = motion_cmd.robot.data.default_joint_pos[:1, robot_ids].to(jp.device)
        # ADAPT_RALLY_AMP_READY_BH=1: the learner is the backhand, whose policy side hides the left arm
        # (ADAPT_RALLY_BH_FREE_LEFT) while it waits after its own ball, so the reference hides it too.
        import os as _os_r
        fh = torch.full((b,), float(_os_r.environ.get("ADAPT_RALLY_AMP_READY_BH", "0") == "1"), device=pos.device)
        t2t = {
            "body_pos_b": (pos_b.reshape(b, -1), motion_cmd.cfg.body_names, 3),
            "body_ori_b": (matrix_from_quat(quat_b)[..., :2].reshape(b, -1), motion_cmd.cfg.body_names, 6),
            "joint_pos": (jp - default, motion_cmd.cfg.amp_joint_names, 1),
            "joint_vel": (jv, motion_cmd.cfg.amp_joint_names, 1),
            # ADAPT_RALLY_AMP_READY_TILT: gravity in the anchor's (torso's) frame, as amp_obs.pelvis_tilt.
            "tilt": (rally_amp.tilt_from(quat, a), (), 2),
        }
        out = []
        for n in names:
            x, nm, per = t2t[n]
            mk = rally_amp.left_arm_mask(nm, per, fh, None)
            if mk is not None and mk.shape[-1] == x.shape[-1]:
                x = x * mk
            if int(x.shape[-1]) != dims[n]:
                raise ValueError(f"amp_ready_obs term {n!r}: reference {x.shape[-1]} vs policy {dims[n]}")
            out.append(x)
        return torch.cat(out, dim=-1)

    def _build_legs_obs_from_motion(self, motion_cmd, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        """The reference side of the legs group, through the same functions as the policy side
        (mjlab.tasks.rally.amp_obs)."""
        from mjlab.tasks.rally import amp_obs as rally_amp

        names, dims = self._legs_spec
        m = motion_cmd.motion
        pos = m.gather_body_pos_w(motion_ids, time_steps)
        quat = m.gather_body_quat_w(motion_ids, time_steps)
        lin = m.gather_body_lin_vel_w(motion_ids, time_steps)
        ang = m.gather_body_ang_vel_w(motion_ids, time_steps)
        anchor = int(motion_cmd.motion_anchor_body_index)
        jp = m.gather_joint_pos(motion_ids, time_steps)
        jv = m.gather_joint_vel(motion_ids, time_steps)
        sub = motion_cmd.amp_joint_subset
        robot_ids = motion_cmd._motion_to_robot_joint_ids
        if sub is not None:
            jp, jv, robot_ids = jp[:, sub], jv[:, sub], robot_ids[sub]
        # Held to the robot's joint limits, as the robot itself is: the references bend the ankle
        # pitch past the G1's limit by up to 0.07 rad, which the robot can never show and the
        # discriminator could use as a tell.
        lim = motion_cmd.robot.data.joint_pos_limits[0, robot_ids].to(jp.device)
        jp = torch.maximum(torch.minimum(jp, lim[:, 1]), lim[:, 0])
        default = motion_cmd.robot.data.default_joint_pos[:1, robot_ids].to(jp.device)
        t2t = {
            "legs_pos_h": rally_amp.legs_pos_from(pos, quat, anchor),
            "pelvis_vel_h": rally_amp.pelvis_vel_from(lin, ang, quat, anchor),
            "joint_pos": jp - default,
            "joint_vel": jv,
        }
        if "torso_up_h" in names:
            t2t["torso_up_h"] = rally_amp.torso_up_from(quat, anchor, list(motion_cmd.cfg.body_names).index("torso_link"))
        if "feet_ground_h" in names:
            bn = list(motion_cmd.cfg.body_names)
            t2t["feet_ground_h"] = rally_amp.feet_ground_from(
                pos, lin, quat, anchor, [bn.index("left_ankle_roll_link"), bn.index("right_ankle_roll_link")])
        if "swing_phase" in names:
            peak = motion_cmd.amp_peak_frames[motion_ids]
            fps = m.fps_values[motion_ids].clamp(min=1.0)
            t2t["swing_phase"] = ((time_steps - peak).to(torch.float32) / fps).clamp(*_phase_bounds()).unsqueeze(-1)
        out = []
        for n in names:
            if n not in t2t:
                raise KeyError(f"amp_legs_obs term {n!r} has no reference-side builder")
            if int(t2t[n].shape[-1]) != dims[n]:
                raise ValueError(f"amp_legs_obs term {n!r}: reference {t2t[n].shape[-1]} vs policy {dims[n]}")
            out.append(t2t[n])
        return torch.cat(out, dim=-1)

    def _build_amp_obs_from_motion(self, motion_cmd, motion_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        body_pos_w = motion_cmd.motion.gather_body_pos_w(motion_ids, time_steps)
        body_quat_w = motion_cmd.motion.gather_body_quat_w(motion_ids, time_steps)
        body_lin_vel_w = motion_cmd.motion.gather_body_lin_vel_w(motion_ids, time_steps)
        body_ang_vel_w = motion_cmd.motion.gather_body_ang_vel_w(motion_ids, time_steps)
        joint_pos_motion = motion_cmd.motion.gather_joint_pos(motion_ids, time_steps)
        joint_vel_motion = motion_cmd.motion.gather_joint_vel(motion_ids, time_steps)
        # The same joint subset the policy side uses (amp_obs.py), read from the same property.
        subset = getattr(motion_cmd, "amp_joint_subset", None)
        if subset is not None:
            joint_pos_motion = joint_pos_motion[:, subset]
            joint_vel_motion = joint_vel_motion[:, subset]
        num_bodies = body_pos_w.shape[1]
        anchor_idx = int(motion_cmd.motion_anchor_body_index)
        anchor_pos_w = body_pos_w[:, anchor_idx].unsqueeze(1).repeat(1, num_bodies, 1)
        anchor_quat_w = body_quat_w[:, anchor_idx].unsqueeze(1).repeat(1, num_bodies, 1)
        body_pos_b, body_quat_b = subtract_frame_transforms(anchor_pos_w, anchor_quat_w, body_pos_w, body_quat_w)
        body_ori_b = matrix_from_quat(body_quat_b)[..., :2].reshape(body_pos_w.shape[0], -1)
        body_lin_vel_b = quat_apply_inverse(body_quat_w.reshape(-1, 4), body_lin_vel_w.reshape(-1, 3)).reshape(
            body_pos_w.shape[0], num_bodies, 3
        )
        body_ang_vel_b = quat_apply_inverse(body_quat_w.reshape(-1, 4), body_ang_vel_w.reshape(-1, 3)).reshape(
            body_pos_w.shape[0], num_bodies, 3
        )
        joint_pos = self._build_joint_rel_obs_from_motion(motion_cmd, joint_pos_motion)
        joint_vel = self._build_joint_vel_obs_from_motion(joint_vel_motion)

        term_to_tensor = {
            "body_pos_b": body_pos_b.reshape(body_pos_w.shape[0], -1),
            "body_ori_b": body_ori_b,
            "body_lin_vel_b": body_lin_vel_b.reshape(body_pos_w.shape[0], -1),
            "body_ang_vel_b": body_ang_vel_b.reshape(body_pos_w.shape[0], -1),
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
        }
        if "swing_phase" in self._amp_term_names:
            # Seconds from the swing's hand-speed peak; the policy side (amp_obs.swing_phase)
            # is seconds from when the timed ball was due. Same clip as there.
            peak = motion_cmd.amp_peak_frames[motion_ids]
            fps = motion_cmd.motion.fps_values[motion_ids].clamp(min=1.0)
            ph = ((time_steps - peak).to(torch.float32) / fps).clamp(*_phase_bounds())
            term_to_tensor["swing_phase"] = ph.unsqueeze(-1)
        if "travel_dir_h" in self._amp_term_names:
            from mjlab.tasks.rally import amp_obs as _rt

            term_to_tensor["travel_dir_h"] = _rt.travel_dir_from(
                body_lin_vel_w, body_quat_w, int(motion_cmd.motion_anchor_body_index))
        if "pelvis_tilt" in self._amp_term_names:
            from mjlab.tasks.rally import amp_obs as _rt

            term_to_tensor["pelvis_tilt"] = _rt.tilt_from(body_quat_w, int(motion_cmd.motion_anchor_body_index))
        if "stroke" in self._amp_term_names:
            term_to_tensor["stroke"] = motion_cmd.amp_stroke_kind[motion_ids].unsqueeze(-1)
        # One-handed backhands: the left arm hidden on backhand clips, as on the policy side.
        from mjlab.tasks.rally import amp_obs as _ra

        kind = motion_cmd.amp_stroke_kind[motion_ids]
        ph_l = None
        try:  # clips without a swing (no peak_index, e.g. the run clips of the goal task) have no phase
            peaks = getattr(motion_cmd, "amp_peak_frames", None)
        except KeyError:
            peaks = None
        if peaks is not None:
            ph_l = (time_steps - peaks[motion_ids]).to(torch.float32) / \
                motion_cmd.motion.fps_values[motion_ids].clamp(min=1.0)
        for tname, names, per in (("body_pos_b", motion_cmd.cfg.body_names, 3), ("body_ori_b", motion_cmd.cfg.body_names, 6),
                                  ("joint_pos", motion_cmd.cfg.amp_joint_names, 1), ("joint_vel", motion_cmd.cfg.amp_joint_names, 1)):
            if names and tname in term_to_tensor:
                mk = _ra.left_arm_mask(names, per, kind, ph_l)
                if mk is not None and mk.shape[-1] == term_to_tensor[tname].shape[-1]:
                    term_to_tensor[tname] = term_to_tensor[tname] * mk
        chunks: list[torch.Tensor] = []
        for name in self._amp_term_names:
            chunk = term_to_tensor[name]
            expected = self._amp_term_dims[name]
            actual = int(chunk.shape[-1])
            if actual != expected:
                raise ValueError(
                    f"AMP term '{name}' dim mismatch: expected={expected}, actual={actual}. "
                    "Check amp_obs config and expert-motion conversion."
                )
            chunks.append(chunk)
        return torch.cat(chunks, dim=-1)

    def _resolve_amp_term_spec(self) -> tuple[tuple[str, ...], dict[str, int]]:
        obs_mgr = getattr(self.env.unwrapped, "observation_manager", None)
        if obs_mgr is None or "amp_obs" not in obs_mgr.active_terms:
            raise KeyError("Observation group 'amp_obs' not found in observation_manager.")
        amp_term_names = tuple(obs_mgr.active_terms["amp_obs"])
        amp_term_dims = obs_mgr.group_obs_term_dim["amp_obs"]
        term_dim_map = {
            term_name: int(prod(dim_tuple)) for term_name, dim_tuple in zip(amp_term_names, amp_term_dims, strict=False)
        }
        supported = {
            "body_pos_b",
            "body_ori_b",
            "body_lin_vel_b",
            "body_ang_vel_b",
            "joint_pos",
            "joint_vel",
            "swing_phase",
            "stroke",
            "travel_dir_h",
            "pelvis_tilt",
        }
        unsupported = [name for name in amp_term_names if name not in supported]
        if unsupported:
            raise KeyError(
                "Unsupported amp_obs term(s) for AMP expert sampling from motion: "
                + ", ".join(unsupported)
            )
        if not amp_term_names:
            raise ValueError("amp_obs has no terms configured.")
        return amp_term_names, term_dim_map

    def _build_joint_rel_obs_from_motion(self, motion_cmd, joint_pos_motion: torch.Tensor) -> torch.Tensor:
        expected_dim = self._amp_term_dims.get("joint_pos", joint_pos_motion.shape[1])
        motion_dim = int(joint_pos_motion.shape[1])
        out_dim = max(int(expected_dim), motion_dim)
        robot_ids = motion_cmd._motion_to_robot_joint_ids
        subset = getattr(motion_cmd, "amp_joint_subset", None)
        if subset is not None:
            robot_ids = robot_ids[subset]
        # The expert batch is sampled from the clips, so its length is the
        # discriminator's batch size, not the number of environments. The
        # default pose is the same in every environment, so take one row and
        # let it broadcast rather than requiring the two to match.
        default_joint_pos = motion_cmd.robot.data.default_joint_pos[:1, robot_ids].to(joint_pos_motion.device)
        rel = joint_pos_motion - default_joint_pos

        out = torch.zeros(joint_pos_motion.shape[0], out_dim, device=joint_pos_motion.device, dtype=joint_pos_motion.dtype)
        out[:, :motion_dim] = rel
        return out[:, :expected_dim]

    def _build_joint_vel_obs_from_motion(self, joint_vel_motion: torch.Tensor) -> torch.Tensor:
        expected_dim = self._amp_term_dims.get("joint_vel", joint_vel_motion.shape[1])
        motion_dim = int(joint_vel_motion.shape[1])
        out_dim = max(int(expected_dim), motion_dim)

        out = torch.zeros(joint_vel_motion.shape[0], out_dim, device=joint_vel_motion.device, dtype=joint_vel_motion.dtype)
        
        out[:, :motion_dim] = joint_vel_motion
        return out[:, :expected_dim]
