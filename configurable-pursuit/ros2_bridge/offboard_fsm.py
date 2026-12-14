"""PX4 Offboard arm / mode state machine (ROS-free core).

Typical PX4 ROS 2 sequence:
  1. Stream OffboardControlMode + TrajectorySetpoint (>= ~1 s / N ticks)
  2. VEHICLE_CMD_DO_SET_MODE → OFFBOARD
  3. VEHICLE_CMD_COMPONENT_ARM_DISARM → arm
  4. Climb with upward ENU vz until takeoff height
  5. RUN_POLICY (or HOLD / LAND / DISARM)

Vehicle status fields are abstracted so SITL dry-run needs no px4_msgs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
# PX4 constants (px4_msgs / uORB). Kept local so dry-run has no ROS dependency.
VEHICLE_CMD_DO_SET_MODE = 176
VEHICLE_CMD_COMPONENT_ARM_DISARM = 400
VEHICLE_CMD_NAV_LAND = 21
PX4_CUSTOM_MAIN_MODE_OFFBOARD = 6
ARMING_STATE_ARMED = 2
NAVIGATION_STATE_OFFBOARD = 14


class OffboardPhase(Enum):
    IDLE = auto()
    PRESTREAM = auto()
    REQUEST_OFFBOARD = auto()
    WAIT_OFFBOARD = auto()
    REQUEST_ARM = auto()
    WAIT_ARM = auto()
    TAKEOFF = auto()
    RUN_POLICY = auto()
    HOLD = auto()
    LAND = auto()
    DISARM = auto()
    FAULT = auto()


@dataclass
class VehicleSnapshot:
    """Minimal PX4 VehicleStatus + height feedback."""

    armed: bool = False
    nav_state_offboard: bool = False
    height_enu_m: float = 0.0
    odom_ok: bool = False
    now_s: float = 0.0


@dataclass
class VehicleCommandOut:
    command: int
    param1: float = 0.0
    param2: float = 0.0
    param3: float = 0.0
    param4: float = 0.0
    param5: float = 0.0
    param6: float = 0.0
    param7: float = 0.0


@dataclass
class SetpointENU:
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0


@dataclass
class FsmConfig:
    rate_hz: float = 50.0
    prestream_seconds: float = 1.0
    command_retry_s: float = 1.0
    mode_timeout_s: float = 5.0
    arm_timeout_s: float = 5.0
    takeoff_height_m: float = 2.0
    takeoff_climb_mps: float = 0.5
    takeoff_height_tol_m: float = 0.15
    land_descend_mps: float = 0.4
    land_height_m: float = 0.15
    require_odom_before_arm: bool = True


@dataclass
class FsmOutput:
    phase: OffboardPhase
    setpoint: SetpointENU
    commands: list[VehicleCommandOut] = field(default_factory=list)
    engage_offboard_stream: bool = True
    allow_policy: bool = False
    note: str = ""


class OffboardFSM:
    """Tick-based FSM. Call `step` at `rate_hz` with fresh VehicleSnapshot."""

    def __init__(self, cfg: FsmConfig | None = None):
        self.cfg = cfg or FsmConfig()
        self.phase = OffboardPhase.IDLE
        self._phase_enter_s: float = 0.0
        self._last_cmd_s: float = -1.0e9
        self._prestream_ticks: int = 0
        self._fault_reason: str = ""
        self._auto_start: bool = False

    @property
    def fault_reason(self) -> str:
        return self._fault_reason

    def request_start(self) -> None:
        """Begin PRESTREAM → OFFBOARD → ARM → TAKEOFF → RUN_POLICY."""
        if self.phase in (OffboardPhase.IDLE, OffboardPhase.FAULT, OffboardPhase.DISARM):
            self._auto_start = True
            self._enter(OffboardPhase.PRESTREAM, now_s=0.0)

    def request_hold(self) -> None:
        if self.phase in (OffboardPhase.RUN_POLICY, OffboardPhase.TAKEOFF):
            self.phase = OffboardPhase.HOLD

    def request_land(self, *, permanent: bool = False, force_disarm: bool = False) -> None:
        """Land; if permanent, clear auto-start so DISARM→IDLE does not re-arm.

        force_disarm: skip soft descent and cut motors immediately. Use after a
        logical capture / Gazebo body clash so the craft stops looking 'alive'
        while the physics engine is still bouncing the rigid body.
        """
        if permanent:
            self._auto_start = False
        if force_disarm:
            if self.phase not in (OffboardPhase.IDLE, OffboardPhase.FAULT):
                self.phase = OffboardPhase.DISARM
                self._last_cmd_s = -1.0e9
            return
        if self.phase not in (OffboardPhase.IDLE, OffboardPhase.DISARM, OffboardPhase.FAULT):
            self.phase = OffboardPhase.LAND
            self._last_cmd_s = -1.0e9
        elif permanent and self.phase == OffboardPhase.DISARM:
            # Stay parked after disarm; do not bounce through IDLE→PRESTREAM.
            pass

    def request_abort(self, reason: str = "operator_abort") -> None:
        self._fault_reason = reason
        self.phase = OffboardPhase.FAULT

    def _enter(self, phase: OffboardPhase, now_s: float) -> None:
        self.phase = phase
        self._phase_enter_s = now_s
        self._last_cmd_s = -1.0e9
        if phase == OffboardPhase.PRESTREAM:
            self._prestream_ticks = 0

    def _maybe_cmd(self, now_s: float, cmd: VehicleCommandOut) -> list[VehicleCommandOut]:
        if now_s - self._last_cmd_s >= self.cfg.command_retry_s:
            self._last_cmd_s = now_s
            return [cmd]
        return []

    def step(self, snap: VehicleSnapshot, policy_sp: SetpointENU | None = None) -> FsmOutput:
        now = float(snap.now_s)
        if self._auto_start and self.phase == OffboardPhase.IDLE:
            self._enter(OffboardPhase.PRESTREAM, now)

        zero = SetpointENU()
        cmds: list[VehicleCommandOut] = []
        note = ""
        allow_policy = False
        sp = zero

        if self.phase == OffboardPhase.IDLE:
            return FsmOutput(self.phase, zero, [], engage_offboard_stream=False, note="idle")

        if self.phase == OffboardPhase.PRESTREAM:
            self._prestream_ticks += 1
            need = max(1, int(round(self.cfg.prestream_seconds * self.cfg.rate_hz)))
            note = f"prestream {self._prestream_ticks}/{need}"
            if self._prestream_ticks >= need:
                self._enter(OffboardPhase.REQUEST_OFFBOARD, now)
            return FsmOutput(self.phase if self.phase == OffboardPhase.PRESTREAM else OffboardPhase.REQUEST_OFFBOARD,
                             zero, [], note=note)

        if self.phase == OffboardPhase.REQUEST_OFFBOARD:
            cmds = self._maybe_cmd(
                now,
                VehicleCommandOut(
                    command=VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0,
                    param2=float(PX4_CUSTOM_MAIN_MODE_OFFBOARD),
                ),
            )
            self._enter(OffboardPhase.WAIT_OFFBOARD, now)
            return FsmOutput(OffboardPhase.WAIT_OFFBOARD, zero, cmds, note="request_offboard")

        if self.phase == OffboardPhase.WAIT_OFFBOARD:
            if snap.nav_state_offboard:
                self._enter(OffboardPhase.REQUEST_ARM, now)
                note = "offboard_ok"
            elif now - self._phase_enter_s > self.cfg.mode_timeout_s:
                self.request_abort("offboard_timeout")
                note = "offboard_timeout"
            else:
                cmds = self._maybe_cmd(
                    now,
                    VehicleCommandOut(
                        command=VEHICLE_CMD_DO_SET_MODE,
                        param1=1.0,
                        param2=float(PX4_CUSTOM_MAIN_MODE_OFFBOARD),
                    ),
                )
                note = "wait_offboard"
            return FsmOutput(self.phase, zero, cmds, note=note)

        if self.phase == OffboardPhase.REQUEST_ARM:
            if self.cfg.require_odom_before_arm and not snap.odom_ok:
                self.request_abort("odom_missing_before_arm")
                return FsmOutput(self.phase, zero, [], note="odom_missing_before_arm")
            cmds = self._maybe_cmd(
                now,
                VehicleCommandOut(command=VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0),
            )
            self._enter(OffboardPhase.WAIT_ARM, now)
            return FsmOutput(OffboardPhase.WAIT_ARM, zero, cmds, note="request_arm")

        if self.phase == OffboardPhase.WAIT_ARM:
            if snap.armed:
                self._enter(OffboardPhase.TAKEOFF, now)
                note = "armed"
            elif now - self._phase_enter_s > self.cfg.arm_timeout_s:
                self.request_abort("arm_timeout")
                note = "arm_timeout"
            else:
                cmds = self._maybe_cmd(
                    now,
                    VehicleCommandOut(command=VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0),
                )
                note = "wait_arm"
            return FsmOutput(self.phase, zero, cmds, note=note)

        if self.phase == OffboardPhase.TAKEOFF:
            # ENU +up; NED conversion happens in the ROS node.
            if snap.height_enu_m >= self.cfg.takeoff_height_m - self.cfg.takeoff_height_tol_m:
                self._enter(OffboardPhase.RUN_POLICY, now)
                note = "takeoff_done"
                sp = zero
            else:
                sp = SetpointENU(vz=self.cfg.takeoff_climb_mps)
                note = f"climb h={snap.height_enu_m:.2f}"
            return FsmOutput(self.phase, sp, [], allow_policy=False, note=note)

        if self.phase == OffboardPhase.RUN_POLICY:
            allow_policy = True
            sp = policy_sp or zero
            note = "run_policy"
            return FsmOutput(self.phase, sp, [], allow_policy=True, note=note)

        if self.phase == OffboardPhase.HOLD:
            return FsmOutput(self.phase, zero, [], allow_policy=False, note="hold")

        if self.phase == OffboardPhase.LAND:
            if snap.height_enu_m <= self.cfg.land_height_m:
                cmds = self._maybe_cmd(
                    now,
                    VehicleCommandOut(command=VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0),
                )
                self._enter(OffboardPhase.DISARM, now)
                note = "landed_disarm"
                sp = zero
            else:
                # Also emit NAV_LAND occasionally for PX4 assistance
                cmds = self._maybe_cmd(now, VehicleCommandOut(command=VEHICLE_CMD_NAV_LAND))
                sp = SetpointENU(vz=-abs(self.cfg.land_descend_mps))
                note = f"land h={snap.height_enu_m:.2f}"
            return FsmOutput(self.phase, sp, cmds, note=note)

        if self.phase == OffboardPhase.DISARM:
            if not snap.armed:
                self._enter(OffboardPhase.IDLE, now)
                note = "disarmed"
            else:
                cmds = self._maybe_cmd(
                    now,
                    VehicleCommandOut(command=VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0),
                )
                note = "wait_disarm"
            return FsmOutput(self.phase, zero, cmds, engage_offboard_stream=True, note=note)

        if self.phase == OffboardPhase.FAULT:
            # Keep streaming zero setpoints so PX4 can stay controllable for manual takeover.
            return FsmOutput(
                self.phase,
                zero,
                [],
                engage_offboard_stream=True,
                allow_policy=False,
                note=self._fault_reason or "fault",
            )

        return FsmOutput(self.phase, zero, [], note="unknown")


def simulate_sitl_handshake(
    *,
    rate_hz: float = 50.0,
    takeoff_height_m: float = 2.0,
    max_seconds: float = 20.0,
) -> list[dict]:
    """Pure simulation of the handshake for unit tests / SITL rehearsal."""
    cfg = FsmConfig(rate_hz=rate_hz, takeoff_height_m=takeoff_height_m, prestream_seconds=1.0)
    fsm = OffboardFSM(cfg)
    fsm.request_start()
    rows: list[dict] = []
    dt = 1.0 / rate_hz
    armed = False
    offboard = False
    height = 0.0
    t = 0.0
    while t < max_seconds:
        if fsm.phase in (OffboardPhase.WAIT_OFFBOARD,) and t > cfg.prestream_seconds + 0.15:
            offboard = True
        if fsm.phase in (OffboardPhase.WAIT_ARM,) and offboard:
            armed = True
        out = fsm.step(
            VehicleSnapshot(
                armed=armed,
                nav_state_offboard=offboard,
                height_enu_m=height,
                odom_ok=True,
                now_s=t,
            ),
        )
        height = max(0.0, height + out.setpoint.vz * dt)
        rows.append(
            {
                "t": round(t, 4),
                "phase": fsm.phase.name,
                "note": out.note,
                "vz": out.setpoint.vz,
                "height": round(height, 4),
                "n_cmd": len(out.commands),
                "allow_policy": out.allow_policy,
            }
        )
        if fsm.phase in (OffboardPhase.RUN_POLICY, OffboardPhase.FAULT, OffboardPhase.IDLE):
            if fsm.phase == OffboardPhase.RUN_POLICY:
                break
            if fsm.phase == OffboardPhase.FAULT:
                break
        t += dt
    return rows
