"""
car_physics.py - Dynamic bicycle-model vehicle with drift-capable tyre physics.

Model summary (integrated in world frame, forces computed in body frame)
-----------------------------------------------------------------------
* Bicycle (single-track) model: front axle at +a, rear axle at -b from the CG.
* Longitudinal weight transfer:   Fz_f = m g b/L - m a_x h/L,   Fz_r = m g a/L + m a_x h/L
  (braking loads the front -> lift-off / trail-braking oversteer; throttle squats the rear).
* Slip angles:  α_f = atan2(v_y + a r, |v_x|) - δ,   α_r = atan2(v_y - b r, |v_x|)
* Lateral tyre force: simplified Pacejka magic formula
      F_y = -μ F_z sin(C atan(Bα - E(Bα - atan Bα)))
* Friction circle on the rear axle: drive/brake force consumes lateral capacity
      F_y,r,max = sqrt((μ F_z,r)^2 - F_x,r^2)  -> power-oversteer & wheelspin
* Handbrake: rear lateral grip x0.38 + locked-wheel rear brake force -> drift entry.
* Drivetrain: torque curve (interpolated), 6-speed + R + N, final drive,
  auto-clutch slip at launch, rev limiter; nitro adds a boost force.
* Low-speed regularisation: blends to the kinematic bicycle model below ~4 m/s
  (slip angles are ill-conditioned when v_x -> 0).

Heading convention (matches Ursina): heading θ in radians, forward = (sin θ, cos θ)
in the (x, z) plane, positive θ / yaw-rate = turning right.
"""
from __future__ import annotations

import math

import numpy as np

from config import CFG, CarConfig

G = 9.81


class Car:
    def __init__(self, cfg: CarConfig = CFG.car, x: float = 0.0, z: float = 0.0, heading: float = 0.0):
        self.cfg = cfg
        self._torque_rpm = np.array([p[0] for p in cfg.torque_curve], np.float64)
        self._torque_nm = np.array([p[1] for p in cfg.torque_curve], np.float64)
        self.auto_gearbox = True          # always automatic: the driver only picks D or R
        self.reset(x, z, heading)

    # ------------------------------------------------------------------ state
    def reset(self, x: float, z: float, heading: float):
        self.pos = np.array([x, z], np.float64)
        self.vel = np.zeros(2, np.float64)
        self.heading = heading
        self.yaw_rate = 0.0
        self.gear = 2                     # index into gear_ratios: 0=R, 1=N, 2=1st ...
        self.direction = "D"              # selector: 'D' (drive) or 'R' (reverse)
        self.rpm = self.cfg.idle_rpm
        self.steer_angle = 0.0
        self.ax = 0.0
        self.nitro_tank = 1.0
        self.nitro_active = False
        self.wheelspin = 0.0
        self.alpha_f = self.alpha_r = 0.0
        self.fz_f = self.fz_r = 0.0
        self.handbrake = False
        self.offroad = False
        self._shift_timer = 0.0

    # --------------------------------------------------------------- helpers
    @property
    def forward(self) -> np.ndarray:
        return np.array([math.sin(self.heading), math.cos(self.heading)])

    @property
    def right(self) -> np.ndarray:
        return np.array([math.cos(self.heading), -math.sin(self.heading)])

    @property
    def vx(self) -> float:
        return float(self.vel @ self.forward)

    @property
    def vy(self) -> float:
        return float(self.vel @ self.right)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.vel))

    @property
    def speed_kmh(self) -> float:
        return self.speed * 3.6

    @property
    def slip_angle_deg(self) -> float:
        """Body slip angle β (angle between heading and velocity) - the drift angle."""
        if self.speed < 1.0:
            return 0.0
        return math.degrees(math.atan2(self.vy, abs(self.vx)))

    @property
    def gear_label(self) -> str:
        return self.direction

    # maximum speed (m/s) in the opposite direction at which D/R may still be selected
    SELECT_MAX_SPEED = 3.0

    def select(self, direction: str) -> bool:
        """Automatic selector: 'D' or 'R'. Refused (-> False) while rolling the other way too fast."""
        if direction == self.direction:
            return True
        wrong_way = self.vx if direction == "R" else -self.vx
        if wrong_way > self.SELECT_MAX_SPEED:
            return False
        self.direction = direction
        self.gear = 0 if direction == "R" else 2
        self._shift_timer = 0.15
        return True

    @property
    def n_gears(self) -> int:
        return len(self.cfg.gear_ratios)

    def shift_up(self):
        if self.gear < self.n_gears - 1 and not (self.gear == 0 and self.vx < -2.0):
            self.gear += 1
            self._shift_timer = 0.15      # short torque cut, like a real shift

    def shift_down(self):
        if self.gear > 1:
            # avoid money-shifts: only downshift if the engine would stay below redline
            if self.gear >= 3:
                ratio = self.cfg.gear_ratios[self.gear - 1]
                rpm_after = abs(self.vx) / self.cfg.wheel_radius * ratio * self.cfg.final_drive * 60 / (2 * math.pi)
                if rpm_after > self.cfg.redline_rpm * 1.02:
                    return
            self.gear -= 1
            self._shift_timer = 0.12
        elif self.gear == 1 and abs(self.vx) < 2.0:
            self.gear = 0  # reverse only when (nearly) stopped

    def engine_torque(self, rpm: float) -> float:
        return float(np.interp(rpm, self._torque_rpm, self._torque_nm))

    @staticmethod
    def _magic(alpha: float, B: float, C: float, E: float) -> float:
        Ba = B * alpha
        return math.sin(C * math.atan(Ba - E * (Ba - math.atan(Ba))))

    # ------------------------------------------------------------------ step
    def update(self, dt: float, steer: float, throttle: float, brake: float, handbrake: bool,
               nitro: bool, offroad: bool = False, substeps: int = 6):
        dt = min(dt, 0.05)
        steer = float(np.clip(steer, -1, 1))
        throttle = float(np.clip(throttle, 0, 1))
        brake = float(np.clip(brake, 0, 1))
        self.handbrake, self.offroad = handbrake, offroad

        if self.auto_gearbox:
            throttle, brake = self._auto_gearbox(throttle, brake)

        h = dt / substeps
        for _ in range(substeps):
            self._substep(h, steer, throttle, brake, handbrake, nitro, offroad)

        # nitro tank bookkeeping
        if not self.nitro_active:
            self.nitro_tank = min(1.0, self.nitro_tank + self.cfg.nitro_refill * dt)
        self._shift_timer = max(0.0, self._shift_timer - dt)

    def _auto_gearbox(self, throttle: float, brake: float):
        """Automatic gearbox with a D / R selector (chosen by the driver via select()).
        R: reverse gear, throttle drives backwards.  D: 1st..6th, upshift near redline, downshift when bogging."""
        c = self.cfg
        if self.direction == "R":
            self.gear = 0
            return throttle, brake
        if self.gear < 2:
            self.gear = 2
        if self._shift_timer <= 0:
            if self.rpm > c.redline_rpm * 0.93 and self.gear < self.n_gears - 1:
                self.shift_up()
            elif self.rpm < 3000 and self.gear > 2:
                self.shift_down()
        return throttle, brake

    def _substep(self, h, steer, throttle, brake, handbrake, nitro, offroad):
        c = self.cfg
        m, I = c.mass, c.inertia
        a, b = c.cg_to_front, c.cg_to_rear
        L = a + b
        fwd, rgt = self.forward, self.right
        vx, vy = float(self.vel @ fwd), float(self.vel @ rgt)
        speed = math.hypot(vx, vy)
        r = self.yaw_rate

        # ---- steering (speed sensitive lock) ----
        max_st = math.radians(c.max_steer_deg) / (1.0 + speed / c.steer_speed_falloff)
        target = steer * max_st
        self.steer_angle += (target - self.steer_angle) * min(1.0, 18.0 * h)
        delta = self.steer_angle

        # ---- vertical loads with longitudinal weight transfer ----
        fz_f = m * G * b / L - m * self.ax * c.cg_height / L
        fz_r = m * G * a / L + m * self.ax * c.cg_height / L
        fz_f, fz_r = max(fz_f, 0.15 * m * G), max(fz_r, 0.15 * m * G)
        self.fz_f, self.fz_r = fz_f, fz_r
        mu = c.mu_offroad if offroad else c.mu

        # ---- engine / drivetrain ----
        ratio = c.gear_ratios[self.gear]
        cut = self._shift_timer > 0
        if ratio != 0.0 and not handbrake:
            eng_rpm = abs(vx) / c.wheel_radius * abs(ratio) * c.final_drive * 60.0 / (2 * math.pi)
            clutch_rpm = c.idle_rpm + throttle * (c.auto_clutch_rpm - c.idle_rpm)
            rpm = max(eng_rpm, clutch_rpm if throttle > 0.02 else c.idle_rpm)
            limiter = rpm >= c.redline_rpm
            torque = 0.0 if (limiter or cut) else self.engine_torque(rpm) * throttle * c.power_scale
            drive = torque * ratio * c.final_drive * c.drivetrain_eff / c.wheel_radius
            # engine braking when off-throttle in gear
            if throttle < 0.02 and abs(vx) > 1.0:
                drive -= math.copysign(0.012 * eng_rpm * abs(ratio) * c.final_drive, vx)
        else:  # neutral or clutch in (handbrake): free revving
            free = c.idle_rpm + throttle * (c.redline_rpm - c.idle_rpm)
            rpm = self.rpm + (free - self.rpm) * min(1.0, 6.0 * h)
            drive = 0.0
        self.rpm = float(np.clip(rpm, c.idle_rpm, c.redline_rpm + 150))

        # nitro (forward gears only)
        self.nitro_active = bool(nitro and self.nitro_tank > 0.0 and self.gear >= 2)
        if self.nitro_active:
            drive += c.nitro_force
            self.nitro_tank = max(0.0, self.nitro_tank - c.nitro_drain * h)
        # soft speed limiter: drive fades out over the last 2 km/h before max_speed_kmh
        if c.max_speed_kmh > 0 and drive > 0:
            drive *= float(np.clip((c.max_speed_kmh - vx * 3.6) / 2.0, 0.0, 1.0))

        # ---- traction limit on the driven (rear) axle -> wheelspin ----
        max_r = mu * fz_r
        if c.normal_driving:              # traction control: never ask the tyres for more than they can give
            drive = math.copysign(min(abs(drive), c.traction_limit * max_r), drive)
        spin = 0.0
        if abs(drive) > max_r:
            spin = (abs(drive) - max_r) / max_r
            drive = math.copysign(max_r, drive)
        self.wheelspin += (min(spin, 1.5) - self.wheelspin) * min(1.0, 10 * h)

        # ---- brakes (oppose forward motion) ----
        sgn = 0.0 if abs(vx) < 0.05 else math.copysign(1.0, vx)
        fb = brake * c.brake_force
        fx_f = -sgn * min(fb * c.brake_bias_front, mu * fz_f)
        fx_r_brake = -sgn * fb * (1 - c.brake_bias_front)
        if handbrake:
            fx_r_brake -= sgn * c.handbrake_force
        fx_r = float(np.clip(drive + fx_r_brake, -mu * fz_r, mu * fz_r))

        # ---- slip angles & lateral tyre forces ----
        vden = max(abs(vx), 1.5)
        dsgn = 1.0 if vx >= 0 else -1.0
        self.alpha_f = math.atan2(vy + a * r, vden) - delta * dsgn
        self.alpha_r = math.atan2(vy - b * r, vden)
        fy_f = -mu * fz_f * self._magic(self.alpha_f, c.tire_B, c.tire_C, c.tire_E)
        cap_r = mu * fz_r * c.rear_grip_factor
        cap_r = math.sqrt(max(cap_r ** 2 - fx_r ** 2, (0.2 * cap_r) ** 2))   # friction circle
        cap_r /= (1.0 + 1.5 * self.wheelspin)
        if handbrake:
            cap_r *= c.handbrake_grip_factor
        fy_r = -cap_r * self._magic(self.alpha_r, c.tire_B, c.tire_C, c.tire_E)

        # ---- resistances ----
        res = c.rolling_resistance + (c.offroad_resistance if offroad else 0.0)
        drag_x = -c.drag_coeff * vx * speed - res * vx
        drag_y = -c.drag_coeff * vy * speed - res * vy

        cd, sd = math.cos(delta), math.sin(delta)
        fx_body = fx_r + fx_f * cd - fy_f * sd + drag_x
        fy_body = fy_r + fx_f * sd + fy_f * cd + drag_y
        torque_z = a * (fy_f * cd + fx_f * sd) - b * fy_r
        if c.normal_driving and not handbrake and speed > 2.0:
            # stability control (ESC): target = kinematic yaw rate for this steering, capped by grip;
            # a yaw moment pulls the car back to it, so it follows the wheel instead of sliding
            r_kin = vx * math.tan(delta) / L
            r_max = 0.85 * mu * G / max(abs(vx), 1.0)
            r_t = max(-r_max, min(r_max, r_kin))
            torque_z += c.esc_gain * I * (r_t - r)
            # and bleed off any sideways slide
            if abs(math.degrees(math.atan2(vy, max(abs(vx), 1e-3)))) > c.esc_slip_deg:
                fy_body -= 0.5 * m * vy * c.esc_gain * 0.3

        # ---- integrate ----
        acc_x, acc_y = fx_body / m, fy_body / m
        self.vel += (acc_x * fwd + acc_y * rgt) * h
        self.yaw_rate += torque_z / I * h
        self.ax += (acc_x - self.ax) * min(1.0, 8.0 * h)   # filtered for load transfer

        # braking must not reverse the car
        new_vx = float(self.vel @ fwd)
        if (brake > 0 or handbrake) and vx * new_vx < 0 and abs(drive) < 1e-3:
            self.vel -= fwd * new_vx

        # ---- low-speed kinematic blend ----
        speed = float(np.linalg.norm(self.vel))
        blend = float(np.clip((speed - 0.5) / 4.0, 0.0, 1.0))
        if blend < 1.0:
            vxn = float(self.vel @ fwd)
            r_kin = vxn * math.tan(delta) / L
            self.yaw_rate = blend * self.yaw_rate + (1 - blend) * r_kin
            vyn = float(self.vel @ rgt)
            self.vel -= rgt * vyn * (1 - blend) * min(1.0, 10 * h)
        if speed < 0.05 and throttle < 0.02:
            self.vel[:] = 0.0
            self.yaw_rate = 0.0

        self.heading += self.yaw_rate * h
        self.pos += self.vel * h

    # ------------------------------------------------------------- telemetry
    def telemetry(self) -> dict:
        return {
            "speed_kmh": self.speed_kmh, "rpm": self.rpm, "gear": self.gear_label,
            "slip_deg": self.slip_angle_deg, "yaw_rate": math.degrees(self.yaw_rate),
            "alpha_f": math.degrees(self.alpha_f), "alpha_r": math.degrees(self.alpha_r),
            "fz_front": self.fz_f, "fz_rear": self.fz_r, "wheelspin": self.wheelspin,
            "nitro": self.nitro_tank, "nitro_on": self.nitro_active,
        }


if __name__ == "__main__":
    # quick sanity run: launch, then handbrake turn
    car = Car()
    for i in range(600):
        t = i / 60
        car.update(1 / 60, steer=0.6 if 4 < t < 7 else 0.0, throttle=1.0 if t < 7 else 0.2,
                   brake=0.0, handbrake=4.0 < t < 4.6, nitro=False)
        if i % 30 == 0:
            tm = car.telemetry()
            print(f"t={t:4.1f}s v={tm['speed_kmh']:6.1f} km/h gear {tm['gear']} rpm {tm['rpm']:5.0f} "
                  f"slip {tm['slip_deg']:+6.1f} deg  Fz f/r {tm['fz_front']:.0f}/{tm['fz_rear']:.0f}")
