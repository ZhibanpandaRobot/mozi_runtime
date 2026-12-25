#!/usr/bin/env python3
"""Explain a web-exported diagnostics JSON (mozi-diagnostics.json) in plain language.

Reads the export saved by the diagnostics page ("export status"), finds why the robot disarmed (went limp)
and prints the likely cause with checks to try.  Rule based, standard library only, so it runs on any
machine with Python 3.9+: no runtime, board or model needed.
"""
import argparse
import json
from pathlib import Path
import sys

# Keep aligned with sketch/mozi_config.h and python/mozi/constants.py (tests/test_fault_report.py checks it).
SERVO_MISSING_CONFIRM_CYCLES = 3
SERVO_FEEDBACK_MAX_AGE_MS = 45
HOST_STALE_MS = 150
IMU_STALE_MS = 500
FEEDBACK_HZ = 100  # MCU state packets per second; servo_missing_counts counts these frames.
# Report thresholds.
MANY_JOINTS_OFFLINE = 5  # This many on several limbs: suspect the whole bus or the power supply.
MISSING_NOTABLE_FRAMES = 20  # 0.2 s of lost feedback in total.
MISSING_TOGETHER_RATIO = 0.1  # Counts within 10 % of each other: the joints dropped out together.
LOAD_SATURATED_PCT = 95
VOLTAGE_SPREAD_V = 0.4
INFERENCE_SLOW_MS = 10
FAULT_SEQUENCE_MATCH = 100  # Commands between the MCU latch and the host fault for them to be one event.

FAULT, WARN, INFO = "fault", "warn", "info"
LEVEL_LABELS = {FAULT: ("故障", "FAULT"), WARN: ("警告", "WARN"), INFO: ("提示", "INFO")}
_ZH_TOKENS = {"left": "左", "right": "右", "hip": "髋", "knee": "膝", "ankle": "踝", "shoulder": "肩",
              "elbow": "肘", "wrist": "腕", "head": "头",
              "yaw": "偏航", "roll": "侧摆", "pitch": "俯仰"}
_LEG_PARTS = ("hip", "knee", "ankle")
_ARM_PARTS = ("shoulder", "elbow", "wrist")


class Report:
    """Collect findings; every text is given in Chinese and English and rendered in one language."""

    def __init__(self, lang):
        self.lang = lang
        self.findings = []

    def t(self, zh, en):
        return zh if self.lang == "zh" else en

    def add(self, level, title, details=(), checks=()):
        self.findings.append({"level": level, "title": title, "details": list(details), "checks": list(checks)})


class Joints:
    """Joint names, IDs and limb grouping taken from the export itself (19 or 21 joints)."""

    def __init__(self, data, report):
        self.names = list(data.get("joints") or [])
        self.ids = list(data.get("ids") or [])
        self.by_id = dict(zip(self.ids, self.names))
        self.t = report.t

    def label(self, servo_id):
        name = self.by_id.get(servo_id)
        if name is None:
            return f"ID {servo_id}"
        return f"ID {servo_id} {name}" + self.t(f"（{zh_name(name)}）", "")

    def labels(self, servo_ids):
        return self.t("、", ", ").join(self.label(servo_id) for servo_id in servo_ids)

    def limb(self, servo_id):
        return limb_of(self.by_id.get(servo_id, ""))

    def limb_ids(self, limb):
        """IDs of one limb in joint-list order, which runs from the body outwards."""
        return [servo_id for servo_id, name in zip(self.ids, self.names) if limb_of(name) == limb]

    def limb_label(self, limb):
        side, part = limb
        zh_side = {"left": "左", "right": "右"}.get(side, "")
        zh_part = {"leg": "腿", "arm": "臂", "head": "头部"}.get(part, "其他")
        en_side = f"{side} " if side else ""
        return self.t(zh_side + zh_part, en_side + part)


def zh_name(name):
    return "".join(_ZH_TOKENS.get(token, token) for token in name.split("_"))


def limb_of(name):
    tokens = name.split("_")
    side = tokens[0] if tokens and tokens[0] in ("left", "right") else None
    if any(token.startswith(_LEG_PARTS) for token in tokens):
        return side, "leg"
    if any(token.startswith(_ARM_PARTS) for token in tokens):
        return side, "arm"
    if "head" in tokens:
        return side, "head"
    return side, "other"


def number(value, default=0):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _cluster(counts):
    """Group (id, count) pairs whose counts lie within MISSING_TOGETHER_RATIO of the group's largest."""
    groups = []
    for servo_id, count in sorted(counts, key=lambda item: -item[1]):
        for group in groups:
            if group[0][1] - count <= group[0][1] * MISSING_TOGETHER_RATIO:
                group.append((servo_id, count))
                break
        else:
            groups.append([(servo_id, count)])
    return groups


def wiring_hint(joints, report, servo_ids):
    """Locate the shared bus segment of joints in one limb that dropped out together."""
    t = report.t
    limb = joints.limb(servo_ids[0])
    chain = joints.limb_ids(limb)
    ordered = [servo_id for servo_id in chain if servo_id in servo_ids]
    first = chain.index(ordered[0])
    downstream = chain[first:]
    lines = []
    if first == 0 and set(downstream) <= set(servo_ids):
        lines.append(t(f"{joints.limb_label(limb)}的全部舵机同时掉线：多半是这条肢体的总线主干、它在主控板/转接板上的接口或供电线。",
                       f"Every servo of the {joints.limb_label(limb)} dropped out: suspect the limb's trunk cable, "
                       f"its port on the main/hub board, or its power lead."))
    elif first > 0:
        upstream = chain[first - 1]
        tail = t("，且其后的关节全部一起掉线" if set(downstream) <= set(servo_ids) else "",
                 ", and every joint after it dropped too" if set(downstream) <= set(servo_ids) else "")
        lines.append(t(f"掉线从 {joints.label(ordered[0])} 开始{tail}：最可疑的是 {joints.label(upstream)} → "
                       f"{joints.label(ordered[0])} 之间的连线和两端插头，其次是 {joints.label(ordered[0])} 本身的接口板"
                       f"（它坏了也会把下游一起带掉）。",
                       f"The dropout starts at {joints.label(ordered[0])}{tail}: suspect first the cable and both "
                       f"plugs between {joints.label(upstream)} and {joints.label(ordered[0])}, then the interface "
                       f"board of {joints.label(ordered[0])} itself (a fault there takes the downstream servos with it)."))
    lines.append(t("（按关节列表从近端到远端的菊花链推断，实际走线以整机为准。）",
                   "(Inferred from a proximal-to-distal daisy chain in joint-list order; check the actual wiring.)"))
    return lines


def wiring_checks(report, moving_joint=None):
    t = report.t
    checks = [
        t("断电后重新插拔这段线两端的插头，检查卡扣、压接和线皮有无磨破。",
          "Power off, reseat both plugs of that cable, and check the latches, crimps and insulation."),
        t("上电保持卸力，在网页「关节」表盯住这些 ID，同时用手弯折附近关节、轻拉线束；出现掉线即可定位到这段线。",
          "Power on but stay disarmed, watch these IDs in the web joint table, and flex the nearby joints and "
          "tug the harness; a dropout pins down the segment."),
        t("直接换一根新线再测；还掉就把可疑舵机和同型号舵机互换总线位置，排除舵机接口板。",
          "Swap in a new cable; if it still drops, swap the suspect servo with one of the same model to rule "
          "out its interface board."),
        t("修好后重启服务（计数清零），走一段时间再导出诊断，确认 servo_missing_counts 不再增长。",
          "After the fix, restart the service (counters reset), walk for a while, export again and confirm "
          "servo_missing_counts stays flat."),
    ]
    if moving_joint:
        checks.insert(1, t(f"这段线跨过 {moving_joint}，走路时反复弯折，重点看转弯处是否被夹或拉得过紧。",
                           f"The cable crosses {moving_joint} and flexes on every step: check the bend for pinching "
                           f"or tension."))
    return checks


SERVO_ERROR_ZH = {"voltage": "电压异常", "encoder": "编码器异常", "overheat": "过温", "overcurrent": "过流", "overload": "过载"}


def servo_error_lines(errors, report, joints):
    return [report.t(f"{joints.label(entry['id'])} 应答时报过错：{'、'.join(SERVO_ERROR_ZH.get(n, n) for n in entry['seen'])}，共 {entry['count']} 帧。",
                     f"{joints.label(entry['id'])} answered with an error status: {', '.join(entry['seen'])}, {entry['count']} frames.")
            for entry in errors]


def analyze_servo_errors(data, report, joints):
    """Error statuses in valid servo replies: overload, heat or supply, not the bus wiring."""
    t = report.t
    errors = data.get("servo_errors") or []
    if errors:
        report.add(WARN, t("舵机报过错误状态（不会触发卸力）", "Servos reported an error status (does not disarm)"),
                   servo_error_lines(errors, report, joints),
                   [t("过载/过流/过温：减轻该关节负载或缩短静止受力时间；舵机进入自身保护后出力会下降。",
                      "Overload/overcurrent/overheat: reduce that joint's load or how long it holds it; a servo in its own "
                      "protection cuts its output."),
                    t("电压异常：检查电池和供电线；编码器异常：检查或更换该舵机。",
                      "Voltage: check the battery and supply leads. Encoder: check or replace that servo.")])


def explain_joints_missing(data, report, joints, offline_ids):
    t = report.t
    details = [t(f"MCU 在使能状态下连续 {SERVO_MISSING_CONFIRM_CYCLES} 个控制周期读不到 {joints.labels(offline_ids)} 的反馈"
                 f"（或最后一次有效反馈超过 {SERVO_FEEDBACK_MAX_AGE_MS} ms），于是锁存故障并对全身舵机执行 torque off：这就是“突然卸力”。",
                 f"While enabled, the MCU got no feedback from {joints.labels(offline_ids)} for "
                 f"{SERVO_MISSING_CONFIRM_CYCLES} control cycles in a row (or the last valid sample got older than "
                 f"{SERVO_FEEDBACK_MAX_AGE_MS} ms), latched a fault and switched torque off on every servo: that is "
                 f"the sudden limpness.")]
    errors = [entry for entry in data.get("servo_errors") or [] if entry.get("id") in offline_ids]
    details += servo_error_lines(errors, report, joints)
    checks = []
    limbs = {joints.limb(servo_id) for servo_id in offline_ids}
    if len(offline_ids) >= MANY_JOINTS_OFFLINE and len(limbs) > 1:
        details.append(t(f"{len(offline_ids)} 个舵机分布在多条肢体上同时掉线，像是整条总线或供电出问题，而不是某一根线。",
                         f"{len(offline_ids)} servos across several limbs dropped together: this points at the whole "
                         f"bus or the power supply, not one cable."))
        checks += [
            t("检查电池电量和主电源线、电源开关、主控板总线接口；大动作时电压是否塌陷（看 servo_voltages_v）。",
              "Check the battery, main power lead, power switch and the bus port on the main board; watch for "
              "voltage collapse under load (servo_voltages_v)."),
            t("检查主控板到各肢体的总线分线板/转接板，以及 UART 线。", "Check the bus hub boards and the UART lead."),
        ]
    elif len(offline_ids) == 1:
        details.append(t("只有一个舵机掉线：多半是它自己的接口板、插头或通往它的那一段线。",
                         "Only one servo dropped: suspect its interface board, its plug, or the cable leading to it."))
        checks += wiring_checks(report)
    else:
        for limb in sorted(limbs, key=str):
            members = [servo_id for servo_id in offline_ids if joints.limb(servo_id) == limb]
            if len(members) > 1:
                details.append(t(f"{joints.labels(members)} 同属{joints.limb_label(limb)}并且同时掉线：问题在它们共用的那段总线，而不是单个舵机。",
                                 f"{joints.labels(members)} share the {joints.limb_label(limb)} and dropped together: "
                                 f"the shared bus segment is at fault, not one servo."))
                details += wiring_hint(joints, report, members)
        moving = _moving_joint(joints, offline_ids)
        checks += wiring_checks(report, moving)
    return details, checks


def _moving_joint(joints, servo_ids):
    """Name the joint just upstream of the dropout (the cable usually bends across it)."""
    limb = joints.limb(servo_ids[0])
    chain = joints.limb_ids(limb)
    first = min(chain.index(servo_id) for servo_id in servo_ids if servo_id in chain)
    return joints.label(chain[first - 1]) if first > 0 else None


def explain_mcu_fault(name, diagnostic, data, report, joints):
    """Return (title, details, checks) for one latched MCU fault reason."""
    t = report.t
    offline = list(diagnostic.get("fault_offline_ids") or [])
    host_age_ms = number(diagnostic.get("fault_host_age_us")) / 1000
    imu_age_ms = number(diagnostic.get("fault_imu_age_us")) / 1000
    if name == "joints_missing":
        details, checks = explain_joints_missing(data, report, joints, offline)
        return t("舵机反馈丢失（joints_missing）", "Servo feedback lost (joints_missing)"), details, checks
    if name == "joint_out_of_range":
        return (t("关节超出编码器范围（joint_out_of_range）", "Joint past the encoder range (joint_out_of_range)"),
                [t(f"{joints.labels(offline) or '某个关节'} 的位置读数低于 0 或高于 4095（被外力推过编码器端点，或零位/中位标定不对），MCU 拒绝继续驱动并卸力。",
                   f"{joints.labels(offline) or 'A joint'} reported a position below 0 or above 4095 (pushed past the "
                   f"encoder end, or a wrong zero/center), so the MCU refused to drive it and disarmed.")],
                [t("卸力状态下把该关节扳回正常范围，确认网页关节表不再显示“超出编码器范围”。",
                   "While disarmed, move the joint back into range until the joint table no longer shows it out of range."),
                 t("在「03 中位与标零」重新标零该关节，检查舵机中位和关节方向配置。",
                   "Re-zero the joint on the zero/center page and check its servo center and direction."),
                 t("检查机械限位：跌倒或撞击时是否被硬掰过限位。", "Check the mechanical stop: was it forced past it in a fall?")])
    if name == "host_watchdog":
        return (t("上位机指令超时（host_watchdog）", "Host command watchdog (host_watchdog)"),
                [t(f"MCU 超过 {HOST_STALE_MS} ms 没收到 Linux 端的新指令（故障时指令年龄 {host_age_ms:.1f} ms），为安全卸力。",
                   f"The MCU got no fresh Linux command for over {HOST_STALE_MS} ms (command age at the fault "
                   f"{host_age_ms:.1f} ms) and disarmed.")],
                [t("查看板端日志里 runtime 是否卡顿、崩溃或重启（policy_inference_ms、overruns）。",
                   "Check the board log for runtime stalls, crashes or restarts (policy_inference_ms, overruns)."),
                 t("确认 CPU 调频与实时线程脚本（cpu-performance、python-rt、router-rt）已启用。",
                   "Confirm the CPU governor and real-time scripts (cpu-performance, python-rt, router-rt) are active."),
                 t("检查 arduino-router 是否被重启或占满 CPU。", "Check whether arduino-router restarted or saturated the CPU.")])
    if name == "bridge_lost":
        return (t("Linux↔MCU 桥断开（bridge_lost）", "Linux-MCU bridge lost (bridge_lost)"),
                [t("MCU 发现与 Linux 的 RPC 桥断开，为安全卸力。",
                   "The MCU lost its RPC bridge to Linux and disarmed.")],
                [t("查看板端 arduino-router 与 mozi 服务日志，确认有无重启、崩溃或 OOM。",
                   "Check the arduino-router and mozi service logs for restarts, crashes or OOM."),
                 t(f"MCU 记录的桥重连次数：{diagnostic.get('bridge_reconnects')}。",
                   f"Bridge reconnects recorded by the MCU: {diagnostic.get('bridge_reconnects')}.")])
    if name == "imu_stale":
        return (t("IMU 数据中断（imu_stale）", "IMU data stale (imu_stale)"),
                [t(f"IMU 样本超过 {IMU_STALE_MS} ms 没更新（故障时 IMU 年龄 {imu_age_ms:.1f} ms），MCU 卸力。",
                   f"No IMU sample for over {IMU_STALE_MS} ms (IMU age at the fault {imu_age_ms:.1f} ms); the MCU disarmed.")],
                [t("检查 IMU 的 I2C/SPI 线和插头是否松动，跌倒时是否受冲击。",
                   "Check the IMU's I2C/SPI wiring and plug; was it hit in a fall?"),
                 t("在诊断页确认 IMU 数据持续刷新、imu_gaps 不增长。",
                   "On the diagnostics page confirm IMU data keeps updating and imu_gaps stays flat.")])
    if name == "preflight_incomplete":
        return (t("预检未完成就上电（preflight_incomplete）", "Armed before preflight finished (preflight_incomplete)"),
                [t("MCU 还没完成舵机预检（commissioning）就收到使能请求。",
                   "The MCU was asked to arm before servo commissioning finished.")],
                [t("等诊断页显示 hardware_ready、全部舵机在线后再进入 walk/play。",
                   "Wait for hardware_ready with every servo online before entering walk/play."),
                 t(f"MCU 预检进度 commission_index = {diagnostic.get('commission_index')}；若卡住，查看对应 ID 是否在线。",
                   f"MCU commissioning index = {diagnostic.get('commission_index')}; if it is stuck, check that ID is online.")])
    if name == "motor_signs_unset":
        return (t("关节方向表未下发就上电（motor_signs_unset）", "Armed before the joint directions were set (motor_signs_unset)"),
                [t("MCU 自桥连接以来还没收到 runtime 下发的本机关节方向表（logs/motor-signs.json），拒绝上电。",
                   "Since the bridge connected the MCU has not received this robot's joint direction table "
                   "(logs/motor-signs.json) from the runtime, so it refused to arm.")],
                [t("runtime 每次收到遥测都会补发方向表；等几秒后关节方向页显示“MCU 已确认”再上电。",
                   "The runtime resends the table on every telemetry packet; wait until the joint direction page "
                   "shows it confirmed, then arm."),
                 t("一直不确认时，检查 Linux 与 MCU 固件是否为同一版本（遥测 MZH4）。",
                   "If it never confirms, check that Linux and the MCU firmware are the same version (telemetry MZH4).")])
    if name == "arm_cancelled":
        return (t("上电过程中被取消（arm_cancelled）", "Arming cancelled (arm_cancelled)"),
                [t("使能过程中上位机指令过期或桥断开，MCU 放弃上电。",
                   "Host commands went stale or the bridge dropped while arming; the MCU gave up.")],
                [t("通常与网络卡顿、网页切换或 runtime 卡顿同时发生；重试一次，仍出现则按 host_watchdog 排查。",
                   "Usually coincides with a stall; retry, and if it repeats check as for host_watchdog.")])
    if name == "invalid_goal":
        return (t("目标位置非法（invalid_goal）", "Invalid goal (invalid_goal)"),
                [t("MCU 收到了无法执行的关节目标（NaN 或越界），拒绝执行并卸力。",
                   "The MCU got a joint goal it cannot execute (NaN or out of range) and disarmed.")],
                [t("检查当时运行的策略输出与 policy_target_limits；确认 Linux 与 MCU 固件版本一致。",
                   "Check the running policy's outputs and policy_target_limits; make sure Linux and MCU firmware match.")])
    return (t(f"MCU 故障：{name}", f"MCU fault: {name}"), [], [])


HOST_BLOCKERS = {
    "no_feedback": ("还没收到 MCU 状态包。", "No MCU state packet yet."),
    "feedback_stale": ("MCU 状态包断流，Linux 一段时间没收到反馈。", "MCU state packets stopped arriving."),
    "joints_offline": ("有舵机不在线。", "Some servos are offline."),
    "joints_out_of_range": ("有关节超出编码器范围。", "A joint is past its encoder range."),
    "bridge_not_ready": ("MCU 报告 RPC 桥未就绪。", "The MCU reports the RPC bridge not ready."),
    "imu_not_ready": ("MCU 报告 IMU 异常。", "The MCU reports the IMU not ready."),
    "mcu_fault": ("MCU 已锁存安全故障（原因见 MCU 诊断）。", "The MCU latched a safety fault (see MCU diagnostics)."),
    "preflight_incomplete": ("MCU 舵机预检未完成。", "MCU servo preflight is incomplete."),
    "imu_stale": ("Linux 端 IMU 数据过期。", "IMU data on Linux is stale."),
    "motor_signs_file_invalid": ("本机关节方向文件 logs/motor-signs.json 无法读取。",
                                 "The joint direction file logs/motor-signs.json cannot be read."),
    "motor_signs_unconfirmed": ("MCU 还没确认本机关节方向表。", "The MCU has not confirmed the joint direction table yet."),
    "fusion_initializing": ("姿态融合还在初始化。", "Attitude fusion is still initializing."),
    "attitude_limit": ("机体倾角超过限制（跌倒保护）。", "Body tilt exceeded the limit (fall guard)."),
}


def analyze_primary(data, report, joints):
    """The cause of the current disarm, from `fault`, `fault_details` and the latched MCU diagnostic."""
    t = report.t
    fault = data.get("fault") or ""
    details = data.get("fault_details") or {}
    diagnostic = data.get("mcu_diagnostic") or {}
    if not fault:
        report.add(INFO, t("当前没有锁存的卸力故障", "No disarm fault is latched"),
                   [t(f"当前模式：{data.get('mode')}。如果卸力发生在服务重启之前，这份导出里已没有证据。",
                      f"Current mode: {data.get('mode')}. A disarm before a service restart leaves no evidence here.")])
        return
    at_mode = details.get("mode")
    context = [t(f"故障信息：{fault}", f"Fault: {fault}")]
    if at_mode:
        steps = details.get("policy_steps")
        context.append(t(f"发生时模式：{at_mode}" + (f"，策略已运行 {steps} 步" if steps else ""),
                         f"Mode at the fault: {at_mode}" + (f", policy step {steps}" if steps else "")))
    if fault.startswith("Policy runaway guard"):
        report.add(FAULT, t("策略输出失控保护", "Policy runaway guard"), context + [
            t("策略输出的关节目标超出安全范围，runtime 改为保持当前姿态（不是 MCU 卸力）。",
              "The policy's raw joint targets went out of the safe range; the runtime holds the measured pose "
              "(not an MCU disarm).")],
            [t("确认 IMU 校准、关节方向和零位正确；观测错误会让策略发散。",
               "Check IMU calibration, joint directions and zeros; wrong observations make a policy diverge."),
             t("确认部署的策略与机器人版本（关节数、URDF）匹配。",
               "Make sure the deployed policy matches this robot (joint count, URDF).")])
        return
    if fault == "MCU stream restarted":
        report.add(FAULT, t("MCU 重启或数据流重新开始", "MCU restarted or its stream restarted"), context + [
            t("Linux 收到的 MCU 序号从头开始，说明 MCU 复位过：常见于供电跌落（大动作电流冲击）或固件崩溃。",
              "MCU sequence numbers restarted, so the MCU reset: usually a supply brownout under a load spike, "
              "or a firmware crash.")],
            [t("检查电池电量、电源线与开关，MCU 是否与舵机共用电源。", "Check the battery, power lead and switch."),
             t("对比 servo_voltages_v 和 battery_min_v，大负载时是否掉压。", "Compare servo voltages under load.")])
        return
    if fault.startswith("Calibration"):
        report.add(FAULT, t("标定/维护操作中断", "Calibration or maintenance interrupted"), context + [
            t("维护模式下网页心跳中断或舵机回执超时，runtime 卸力。",
              "The page heartbeat stopped or a servo reply timed out during maintenance.")],
            [t("保持网页在前台，检查网络；回执超时则检查对应舵机是否在线。",
               "Keep the page open and the network stable; for a reply timeout check that servo is online.")])
        return
    blockers = list(details.get("blockers") or [])
    if not fault.startswith("Safety fault") or not blockers:
        report.add(FAULT, t("卸力原因", "Disarm reason"), context)
        return
    names = list(diagnostic.get("fault_names") or [])
    if "mcu_fault" in blockers and names:
        same_event = None
        if diagnostic.get("fault_command_sequence") is not None and details.get("mcu_command_sequence") is not None:
            gap = details["mcu_command_sequence"] - diagnostic["fault_command_sequence"]
            same_event = 0 <= gap <= FAULT_SEQUENCE_MATCH
        if same_event is False:
            context.append(t("注意：MCU 锁存的故障序号与这次卸力对不上，下面的 MCU 原因可能来自更早的一次故障。",
                             "Note: the MCU's latched fault does not match this disarm by sequence; the MCU reason "
                             "below may be from an earlier fault."))
        for name in names:
            title, extra, checks = explain_mcu_fault(name, diagnostic, data, report, joints)
            report.add(FAULT, title, context + extra, checks)
            context = []
        count = number(diagnostic.get("fault_count"))
        if count > 1:
            report.add(INFO, t(f"MCU 自上电以来已锁存 {count} 次故障", f"The MCU latched {count} faults since boot"),
                       [t("说明这不是第一次；MCU 诊断只保存最近一次故障，可结合 servo_missing_counts 看哪个关节反复出问题。",
                          "This is not the first one; the MCU keeps only the latest fault, so compare "
                          "servo_missing_counts to see which joints keep failing.")])
        blockers = [blocker for blocker in blockers if blocker != "mcu_fault"]
    lines = [t(f"{blocker}：{HOST_BLOCKERS[blocker][0]}", f"{blocker}: {HOST_BLOCKERS[blocker][1]}")
             if blocker in HOST_BLOCKERS else blocker for blocker in blockers]
    if lines:
        report.add(FAULT, t("上位机安全检查不通过", "Host safety check failed"), context + lines,
                   _blocker_checks(blockers, report, details, joints))


def _blocker_checks(blockers, report, details, joints):
    t = report.t
    checks = []
    if "joints_offline" in blockers:
        offline = details.get("offline_ids") or []
        if offline:
            _, checks_offline = explain_joints_missing({}, report, joints, offline)
            checks += [t(f"离线 ID：{joints.labels(offline)}。", f"Offline IDs: {joints.labels(offline)}.")] + checks_offline
    if "feedback_stale" in blockers or "no_feedback" in blockers:
        checks.append(t("检查 MCU 是否复位、arduino-router 是否运行、UART 是否正常。",
                        "Check for an MCU reset, that arduino-router runs, and the UART link."))
    if "imu_stale" in blockers or "imu_not_ready" in blockers:
        checks.append(t("检查 IMU 接线，诊断页确认 IMU 持续刷新。", "Check IMU wiring; confirm IMU updates on the diagnostics page."))
    if "joints_out_of_range" in blockers:
        checks.append(t("卸力后把关节扳回范围内，并重新标零。", "Move the joint back into range and re-zero it."))
    if "attitude_limit" in blockers:
        checks.append(t("机体倾角过大触发跌倒保护；扶正后重新进入中立位。",
                        "Tilt exceeded the fall limit; stand the robot up and enter neutral again."))
    return checks


def analyze_servo_bus(data, report, joints, primary_offline):
    """Cumulative per-ID dropouts since the runtime started (one count per 100 Hz state frame)."""
    t = report.t
    counts = data.get("servo_missing_counts") or []
    pairs = [(servo_id, count) for servo_id, count in zip(joints.ids, counts) if number(count) >= MISSING_NOTABLE_FRAMES]
    if not pairs:
        return
    lines = [t(f"{joints.label(servo_id)}：{count} 帧（约 {count / FEEDBACK_HZ:.1f} 秒）",
               f"{joints.label(servo_id)}: {count} frames (about {count / FEEDBACK_HZ:.1f} s)")
             for servo_id, count in sorted(pairs, key=lambda item: -item[1])]
    checks = []
    limbs = {}
    for servo_id, count in pairs:
        limbs.setdefault(joints.limb(servo_id), []).append((servo_id, count))
    for limb, members in limbs.items():
        for group in _cluster(members):
            if len(group) < 2:
                continue
            ids = [servo_id for servo_id, _ in group]
            lines.append(t(f"{joints.labels(ids)} 的掉线次数几乎相同：它们总是一起掉，问题在共用的那段线束。",
                           f"{joints.labels(ids)} have nearly equal dropout counts: they always drop together, so "
                           f"their shared harness segment is at fault."))
            lines += wiring_hint(joints, report, ids)
            if not set(ids) & set(primary_offline):
                checks += wiring_checks(report, _moving_joint(joints, ids))
    level = WARN
    title = t("舵机总线掉线累计（自服务启动以来）", "Servo bus dropouts since the service started")
    if set(primary_offline) & {servo_id for servo_id, _ in pairs}:
        lines.append(t("这些计数与本次卸力的掉线 ID 吻合，说明是反复发生的间歇性断连，而不是偶发一次。",
                       "These counts match the IDs of this disarm: the link drops intermittently and repeatedly, "
                       "not just once."))
    report.add(level, title, lines, checks)


def analyze_power_and_load(data, report, joints, primary_offline):
    t = report.t
    voltages = [number(v, None) for v in data.get("servo_voltages_v") or []]
    known = [(servo_id, v) for servo_id, v in zip(joints.ids, voltages) if v]
    warn_v = number(data.get("battery_low_warn_v"), 0)
    if known:
        low_id, low_v = min(known, key=lambda item: item[1])
        high_v = max(v for _, v in known)
        if warn_v and low_v < warn_v:
            report.add(WARN, t(f"电压偏低：最低 {low_v:.1f} V（告警线 {warn_v:.1f} V）",
                               f"Low voltage: {low_v:.1f} V minimum (warning at {warn_v:.1f} V)"),
                       [t(f"最低的是 {joints.label(low_id)}。低压会让舵机复位或掉线。",
                          f"Lowest at {joints.label(low_id)}. Low voltage resets servos or drops them off the bus.")],
                       [t("充电或换电池后再测。", "Charge or swap the battery and retest.")])
        elif high_v - low_v >= VOLTAGE_SPREAD_V:
            report.add(WARN, t(f"各舵机电压相差 {high_v - low_v:.1f} V", f"Servo voltages differ by {high_v - low_v:.1f} V"),
                       [t(f"最低在 {joints.label(low_id)}：这条供电路径上可能有接触电阻。",
                          f"Lowest at {joints.label(low_id)}: that supply path may have contact resistance.")],
                       [t("检查该肢体供电线和插头是否发热、松动。", "Check that limb's power lead and plugs for heat or looseness.")])
    temps = [number(v, None) for v in data.get("servo_temps_c") or []]
    warn_c = number(data.get("servo_temp_warn_c"), 0)
    hot = [(servo_id, c) for servo_id, c in zip(joints.ids, temps) if c and warn_c and c >= warn_c]
    if hot:
        report.add(WARN, t("舵机温度过高", "Servos running hot"),
                   [t(f"{joints.label(servo_id)}：{c} °C", f"{joints.label(servo_id)}: {c} °C") for servo_id, c in hot],
                   [t("停机冷却，检查是否卡滞或长时间顶着负载。", "Let them cool; check for binding or sustained load.")])
    playback = data.get("last_playback") or {}
    summary = playback.get("summary") or {}
    load = number(summary.get("max_load_pct"))
    if load >= LOAD_SATURATED_PCT:
        name = summary.get("max_load_joint")
        servo_id = next((sid for sid, joint in zip(joints.ids, joints.names) if joint == name), None)
        lines = [t(f"上一次动作 {playback.get('policy')} 中 {joints.label(servo_id) if servo_id else name} 负载达到 {load:.0f}%（饱和）。",
                   f"During the last motion {playback.get('policy')}, {joints.label(servo_id) if servo_id else name} "
                   f"reached {load:.0f}% load (saturated).")]
        if servo_id in primary_offline or (servo_id and any(joints.limb(servo_id) == joints.limb(o) for o in primary_offline)):
            lines.append(t("它正好在掉线的那条肢体上：大电流时接触不良的插头压降更大，更容易让舵机复位掉线。",
                           "It is on the limb that dropped out: high current makes a poor contact sag more, "
                           "which resets servos."))
        report.add(INFO, t("舵机负载饱和", "Servo load saturated"), lines)


def analyze_motion(data, report):
    t = report.t
    playback = data.get("last_playback") or {}
    summary = playback.get("summary") or {}
    if summary.get("verdict") == "fail":
        report.add(INFO, t(f"上一次动作 {playback.get('policy')} 判定失败", f"Last motion {playback.get('policy')} failed"),
                   [t(f"结束原因 {playback.get('reason')}，最大倾角 {summary.get('max_tilt_deg')}°，运行 {number(playback.get('elapsed_s')):.1f} 秒。",
                      f"Ended by {playback.get('reason')}, max tilt {summary.get('max_tilt_deg')} deg, "
                      f"ran {number(playback.get('elapsed_s')):.1f} s.")])
    if number(data.get("policy_runaway_trips")):
        report.add(WARN, t(f"策略失控保护已触发 {data['policy_runaway_trips']} 次", f"Policy runaway guard tripped {data['policy_runaway_trips']} times"))
    inference = number(data.get("policy_inference_ms"))
    if inference >= INFERENCE_SLOW_MS:
        report.add(WARN, t(f"策略推理偏慢：{inference:.1f} ms", f"Slow policy inference: {inference:.1f} ms"),
                   [t("超过 10 ms 会挤占 50 Hz 控制周期。", "Above 10 ms it crowds the 50 Hz control period.")],
                   [t("确认 CPU 调频为 performance，并关闭不必要的进程。", "Pin the CPU governor to performance.")])
    for name, error in (data.get("policy_errors") or {}).items():
        report.add(INFO, t(f"策略 {name} 加载失败", f"Policy {name} failed to load"), [str(error)])


def analyze_link(data, report):
    t = report.t
    counters = [
        ("overruns", "Linux 控制循环超时", "Linux control overruns"),
        ("mcu_overruns", "MCU 控制循环超时", "MCU control overruns"),
        ("report_drops", "状态包丢弃", "Dropped state reports"),
        ("invalid_feedback", "非法状态包", "Invalid state packets"),
        ("mcu_invalid_commands", "MCU 拒收的指令", "Commands rejected by the MCU"),
        ("imu_gaps", "IMU 样本断档", "IMU sample gaps"),
    ]
    lines = [t(f"{zh}：{data[key]}", f"{en}: {data[key]}") for key, zh, en in counters if number(data.get(key))]
    diagnostic = data.get("mcu_diagnostic") or {}
    if number(diagnostic.get("rejected_count")):
        lines.append(t(f"MCU 拒收 {diagnostic['rejected_count']} 次：{', '.join(diagnostic.get('rejection_names') or [])}",
                       f"MCU rejected {diagnostic['rejected_count']}: {', '.join(diagnostic.get('rejection_names') or [])}"))
    servo = data.get("servo_diagnostic") or {}
    for key, value in (servo.get("counters") or {}).items():
        if number(value):
            lines.append(f"servo_diagnostic.{key}: {value}")
    if lines:
        checks = []
        if number((servo.get("counters") or {}).get("checksum_errors")) or number((servo.get("counters") or {}).get("length_errors")):
            checks.append(t("舵机总线有校验/长度错误：多为线材干扰、接触不良或线太长。",
                            "Checksum/length errors on the servo bus: usually noise, a poor contact or long cable."))
        if number((servo.get("counters") or {}).get("device_errors")) and "servo_errors" not in data:
            checks.append(t("device_errors 是舵机带错误状态的应答（过载、过流、电压等），旧固件把它们当成缺帧；先看负载和供电，"
                            "不是线的问题。升级固件后可看到具体原因。",
                            "device_errors are replies with an error status (overload, overcurrent, voltage...); this older "
                            "firmware counted them as missing. Check load and supply, not the cable; newer firmware names the "
                            "cause."))
        if number((servo.get("counters") or {}).get("duplicate_ids")):
            checks.append(t("出现重复 ID：两个舵机设成了同一个 ID，在标定页逐个检查。",
                            "Duplicate IDs: two servos share an ID; check them one by one."))
        report.add(INFO, t("链路计数", "Link counters"), lines, checks)
    drift = data.get("gyro_drift_warning") or {}
    if drift.get("drifting"):
        report.add(INFO, t(f"陀螺仪零偏漂移 {number(drift.get('deg_s')):.2f}°/s", f"Gyro bias drift {number(drift.get('deg_s')):.2f} deg/s"),
                   [t("静止时角速度不为零，会影响策略观测，但不会直接导致卸力。",
                      "Nonzero rate at rest skews policy observations but does not disarm by itself.")],
                   [t("机体预热后在诊断页重新做陀螺仪校准。", "Recalibrate the gyro on the diagnostics page after warm-up.")])


def analyze(data, lang="zh"):
    """Return the report as a list of findings, most important first."""
    report = Report(lang)
    joints = Joints(data, report)
    diagnostic = data.get("mcu_diagnostic") or {}
    details = data.get("fault_details") or {}
    primary_offline = list(diagnostic.get("fault_offline_ids") or details.get("offline_ids") or [])
    analyze_primary(data, report, joints)
    analyze_servo_bus(data, report, joints, primary_offline)
    analyze_servo_errors(data, report, joints)
    analyze_power_and_load(data, report, joints, primary_offline)
    analyze_motion(data, report)
    analyze_link(data, report)
    if "fault_events" not in data:
        report.add(INFO, report.t("这是精简导出（只有当前状态）", "This is a status-only export"),
                   [report.t("完整导出还包含事件环、MCU 舵机诊断和故障前的指令记录；导出时如提示“完整日志导出失败”，请重试或用 GET /api/diagnostics。",
                             "A full export adds the event ring, MCU servo diagnostics and command history; if the "
                             "page reported a failed full export, retry or use GET /api/diagnostics.")])
    return report.findings


def render(data, findings, lang="zh"):
    zh = lang == "zh"
    head = (f"MOZI 诊断分析  导出时间 {data.get('exported_at', '?')}  机器人 {data.get('name', '?')}  "
            f"舵机 {data.get('servo_model', '?')}  关节 {len(data.get('joints') or [])}"
            if zh else
            f"MOZI diagnostics report  exported {data.get('exported_at', '?')}  robot {data.get('name', '?')}  "
            f"servo {data.get('servo_model', '?')}  joints {len(data.get('joints') or [])}")
    out = [head, ""]
    primary = [finding for finding in findings if finding["level"] == FAULT]
    out.append("== 结论 ==" if zh else "== Summary ==")
    if primary:
        out.append(("卸力原因：" if zh else "Disarm cause: ") + ("；" if zh else "; ").join(f["title"] for f in primary))
    else:
        out.append("没有发现锁存的卸力故障。" if zh else "No latched disarm fault found.")
    out.append("")
    for finding in findings:
        label = LEVEL_LABELS[finding["level"]][0 if zh else 1]
        out.append(f"[{label}] {finding['title']}")
        out += [f"    {line}" for line in finding["details"]]
        if finding["checks"]:
            out.append("    排查步骤：" if zh else "    Checks:")
            out += [f"      {index}. {check}" for index, check in enumerate(finding["checks"], 1)]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", help="mozi-diagnostics.json exported from the web page, or - for stdin")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--json", action="store_true", help="print the findings as JSON")
    args = parser.parse_args(argv)
    text = sys.stdin.read() if args.export == "-" else Path(args.export).read_text(encoding="utf-8-sig")
    data = json.loads(text)
    findings = analyze(data, args.lang)
    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(render(data, findings, args.lang))


if __name__ == "__main__":
    main()
